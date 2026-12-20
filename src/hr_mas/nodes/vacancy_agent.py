"""Нода vacancy-агента: LLM с MCP-инструментами SuperJob."""

import logging

from langchain_core.messages import HumanMessage, SystemMessage

from hr_mas.acl import (
    REVIEWER_NAME,
    USER_NAME,
    VACANCY_AGENT_NAME,
    FipaACLProtoMsg,
    build_acl_message,
    to_agent_messages,
)
from hr_mas.config import DEFAULT_MODEL
from hr_mas.llm import LlmResponse, llm_call
from hr_mas.prompts import vacancy_agent_prompt, vacancy_agent_revision_prompt
from hr_mas.state import AgentState

logger = logging.getLogger(__name__)


def vacancy_agent(state: AgentState, openai_tools: list[dict]) -> dict:
    """LLM-агент. Сам решает, какие тулы и сколько раз вызывать.

    На первом входе в ``acl_history_review`` кладётся запрос пользователя
    (``inform``). Финальный ответ уходит ревьюеру как ``request``. На
    повторном входе после ``refuse`` история общения с ревьюером добавляется
    в диалог сообщениями ``AIMessage`` (пользователь — ``HumanMessage``,
    вид ``«sender: content»``), а в system prompt — инструкция переписать ответ.

    Args:
        state: состояние графа.
        openai_tools: tool-схемы MCP-инструментов в формате OpenAI.

    Returns:
        Обновления состояния: ``messages``, метрики LLM, ``analityc_answer``
        и ``acl_history_review`` с новым ``request``.
    """
    review_history: list[FipaACLProtoMsg] = list(
        state.get("acl_history_review") or []
    )
    if not review_history:
        review_history.append(
            build_acl_message(
                USER_NAME, VACANCY_AGENT_NAME, "inform", state["user_input"]
            )
        )

    review_context = to_agent_messages(review_history, include_user=False)
    system = SystemMessage(content=_build_system_prompt(bool(review_context)))

    context = state["messages"] or [HumanMessage(content=state["user_input"])]

    dialog = [
        system,
        *context,
        *review_context,
    ]
    model = state.get("models", {}).get("vacancy_agent", DEFAULT_MODEL)
    response: LlmResponse = llm_call(dialog, tools=openai_tools, model=model)
    result = response.response

    assistant_msg: dict = {"role": "assistant", "content": result.content or ""}

    final_answer = "Не удалось получить ответ агента!"

    if result.tool_calls:
        assistant_msg["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
            for tc in result.tool_calls
        ]

    else:
        final_answer = result.content or ""
        logger.info("Аналитик предоставил итоговый ответ")
        review_history.append(
            build_acl_message(
                VACANCY_AGENT_NAME, REVIEWER_NAME, "request", final_answer
            )
        )

    return {
        "messages": state["messages"] + [assistant_msg],
        "input_tokens": response.input_tokens,
        "output_tokens": response.output_tokens,
        "price": response.price,
        "llm_elapsed_time": response.elapsed_ms,
        "analityc_iterations": state["analityc_iterations"] + 1,
        "analityc_answer": final_answer,
        "acl_history_review": review_history,
    }


def _build_system_prompt(with_review_history: bool) -> str:
    """System prompt агента: правила + инструкция на случай ревью."""
    if not with_review_history:
        return vacancy_agent_prompt
    return vacancy_agent_prompt + "\n\n" + vacancy_agent_revision_prompt
