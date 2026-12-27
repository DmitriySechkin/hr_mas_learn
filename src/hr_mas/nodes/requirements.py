"""Узлы сбора требований для мок-собеседования.

Схема ветки: ReAct-агент ``requirements_agent`` сам решает, нужны ли
инструменты; ``requirements_tools`` выполняет tool_calls; после ответа без
tool_calls ``requirements_finalize`` формирует structured output
``Requirements``.
"""

import json
import logging

from hr_mas.config import DEFAULT_MODEL
from hr_mas.llm import LlmResponse, llm_call
from hr_mas.messages import to_openai_messages
from hr_mas.prompts import (
    requirements_agent_prompt,
    requirements_finalize_prompt,
)
from hr_mas.schemas import Requirements
from hr_mas.state import AgentState

logger = logging.getLogger(__name__)

REQUIREMENTS_TOOL_NAMES = {"search_vacancies", "get_vacancy_details"}


def _content_to_str(result) -> str:
    """MCP возвращает list[Content] — склеиваем в одну строку."""
    if isinstance(result, list):
        parts = []
        for item in result:
            if hasattr(item, "text"):
                parts.append(item.text)
            elif isinstance(item, dict) and "text" in item:
                parts.append(item["text"])
            else:
                parts.append(str(item))
        return "\n".join(parts)
    if hasattr(result, "text"):
        return result.text
    return str(result)


def _filter_requirements_tools(openai_tools: list[dict] | None) -> list[dict]:
    """Оставить только инструменты, нужные для сбора требований."""
    return [
        tool
        for tool in (openai_tools or [])
        if (tool.get("function") or {}).get("name") in REQUIREMENTS_TOOL_NAMES
    ]


def _openai_context(messages) -> list[dict]:
    """Привести историю к dict-сообщениям OpenAI.

    В графе после ``add_messages`` лежат объекты LangChain, а при прямом
    вызове ноды из тестов/ноутбука — уже готовые dict-сообщения.
    """
    if not messages:
        return []
    if isinstance(messages[0], dict):
        return list(messages)
    return to_openai_messages(messages)


def _finalize_context(messages) -> list[dict]:
    """Подготовить историю для finalize без объявленных инструментов.

    В запросе finalize нет ``tools``, поэтому OpenAI отклоняет историю,
    содержащую assistant-сообщения с ``tool_calls`` или сообщения
    ``role="tool"``. Заменяем такие сообщения обычным текстом, сохраняя
    информацию о вызовах и результатах инструментов.
    """
    context: list[dict] = []
    for message in messages:
        role = message.get("role")
        if not role:
            continue

        content = message.get("content") or ""
        tool_calls = message.get("tool_calls") or []

        if role == "tool":
            context.append(
                {
                    "role": "user",
                    "content": f"Результат инструмента:\n{content}",
                }
            )
        elif role == "assistant" and tool_calls:
            calls = []
            for tool_call in tool_calls:
                function = tool_call.get("function") or {}
                calls.append(
                    f"{function.get('name', 'tool')}"
                    f"({function.get('arguments', '{}')})"
                )
            prefix = f"{content}\n" if content else ""
            context.append(
                {
                    "role": "assistant",
                    "content": prefix
                    + "Вызов инструментов: "
                    + "; ".join(calls),
                }
            )
        else:
            context.append({"role": role, "content": content})
    return context


def requirements_agent(state: AgentState, openai_tools: list[dict]) -> dict:
    """ReAct-агент: сам решает, нужны ли инструменты для сбора требований."""
    logger.info("Вызвана нода: requirements_agent")
    context = _openai_context(state.get("messages")) or [
        {"role": "user", "content": state["user_input"]}
    ]
    dialog = [
        {"role": "system", "content": requirements_agent_prompt},
        *context,
    ]

    model = state.get("models", {}).get("requirements_agent", DEFAULT_MODEL)
    tools = _filter_requirements_tools(openai_tools)
    response: LlmResponse = llm_call(
        dialog, tools=tools or None, model=model
    )
    result = response.response

    if isinstance(result, str):
        content = result
        tool_calls = []
    else:
        content = getattr(result, "content", "") or ""
        tool_calls = getattr(result, "tool_calls", None) or []

    assistant_msg: dict = {"role": "assistant", "content": content}
    if tool_calls:
        assistant_msg["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
            for tc in tool_calls
        ]
        print(
            "[requirements_agent] вызывает: "
            f"{[tc.function.name for tc in tool_calls]}"
        )
    else:
        print("[requirements_agent] ответ готов — иду в finalize")

    return {
        "messages": [assistant_msg],
        "requirements_iterations": int(
            state.get("requirements_iterations") or 0
        )
        + 1,
        "input_tokens": response.input_tokens,
        "output_tokens": response.output_tokens,
        "price": response.price,
        "llm_elapsed_time": response.elapsed_ms,
    }


async def requirements_tools(state: AgentState, mcp_client) -> dict:
    """Выполнить tool_calls из последнего assistant-сообщения."""
    logger.info("Вызвана нода: requirements_tools")
    messages = _openai_context(state.get("messages"))
    if not messages:
        return {"messages": []}

    last_msg = messages[-1]
    tool_calls = last_msg.get("tool_calls") or []
    new_messages: list[dict] = []

    for tc in tool_calls:
        function = tc.get("function") or {}
        name = function.get("name") or ""
        arguments = function.get("arguments") or "{}"

        try:
            args = json.loads(arguments)
        except (json.JSONDecodeError, TypeError):
            args = {}

        print(f"[requirements_tools] {name}({args})")
        try:
            result = await mcp_client.call_mcp_tool(name, args)
            content_str = _content_to_str(result)
        except Exception as exc:
            content_str = json.dumps({"error": str(exc)}, ensure_ascii=False)
            print(f"[requirements_tools] ОШИБКА: {exc}")

        new_messages.append(
            {
                "role": "tool",
                "tool_call_id": tc.get("id"),
                "content": content_str,
            }
        )

    return {"messages": new_messages}


def requirements_finalize(state: AgentState) -> dict:
    """Сформировать structured output ``Requirements`` по диалогу и тулам."""
    logger.info("Вызвана нода: requirements_finalize")
    dialog = [
        {"role": "system", "content": requirements_finalize_prompt},
        *_finalize_context(_openai_context(state.get("messages"))),
        {"role": "user", "content": "Сформируй Requirements."},
    ]
    model = state.get("models", {}).get("requirements_finalize", DEFAULT_MODEL)
    result: LlmResponse = llm_call(dialog, structure=Requirements, model=model)
    req = result.response
    if isinstance(req, Requirements):
        req = req.model_dump()

    return {
        "requirements": req,
        "interview_brief": {
            "role": req["role"],
            "level": req["level"],
            "total_questions": req.get("total_questions") or 7,
        },
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "price": result.price,
        "llm_elapsed_time": result.elapsed_ms,
    }
