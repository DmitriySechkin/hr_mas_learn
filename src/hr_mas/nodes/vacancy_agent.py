"""Нода vacancy-агента: LLM с MCP-инструментами SuperJob."""

import logging

from hr_mas.acl import (
    REVIEWER_NAME,
    USER_NAME,
    VACANCY_AGENT_NAME,
    FipaACLProtoMsg,
    build_acl_message,
    to_agent_messages,
)
from hr_mas.config import DEFAULT_MODEL
from hr_mas.limits import MAX_ANALITYC_ITERATIONS
from hr_mas.llm import LlmResponse, llm_call
from hr_mas.messages import to_openai_messages
from hr_mas.prompts import (
    vacancy_agent_forced_final_prompt,
    vacancy_agent_prompt,
    vacancy_agent_revision_prompt,
)
from hr_mas.state import AgentState

logger = logging.getLogger(__name__)


def vacancy_agent(state: AgentState, openai_tools: list[dict]) -> dict:
    """LLM-агент. Сам решает, какие тулы и сколько раз вызывать.

    На первом входе в ``acl_history_review`` кладётся запрос пользователя
    (``inform``). Финальный ответ уходит ревьюеру как ``request``. На
    повторном входе после ``refuse`` история общения с ревьюером добавляется
    в диалог dict-сообщениями с ``role="assistant"`` (пользователь — с
    ``role="user"``, вид ``«sender: content»``), а в system prompt —
    инструкция переписать ответ.
    После исчерпания ``MAX_ANALITYC_ITERATIONS`` включается вынужденный
    финальный проход: ``llm_call`` вызывается без ``tools``, а ответ также
    отправляется ревьюеру.

    Args:
        state: состояние графа.
        openai_tools: tool-схемы MCP-инструментов в формате OpenAI.

    Returns:
        Обновления состояния: ``messages``, метрики LLM, ``analityc_answer``,
        ``acl_history_review`` с новым ``request``, а также признаки
        ``force_final_answer`` / ``final_answer_forced``.
    """
    logger.info("Вызвана нода: vacancy_agent")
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
    # Вынужденный проход: либо флаг уже выставлен после лимита итераций,
    # либо лимит достигнут, а модель опять попросила инструмент.
    forced = bool(state.get("force_final_answer")) or (
        int(state.get("analityc_iterations") or 0) >= MAX_ANALITYC_ITERATIONS
    )
    system = {
        "role": "system",
        "content": _build_system_prompt(bool(review_context), forced=forced),
    }

    context = to_openai_messages(state.get("messages")) or [
        {"role": "user", "content": state["user_input"]}
    ]

    dialog = [
        system,
        *context,
        *review_context,
    ]
    model = state.get("models", {}).get("vacancy_agent", DEFAULT_MODEL)
    # На вынужденном проходе tools не передаются вовсе — модель не может
    # запросить инструмент и обязана дать финальный ответ.
    response: LlmResponse = llm_call(
        dialog,
        tools=None if forced else openai_tools,
        model=model,
    )
    result = response.response

    assistant_msg: dict = {"role": "assistant", "content": result.content or ""}

    final_answer = "Не удалось получить ответ агента!"

    # В вынужденном режиме tool_calls игнорируются: ответ уходит ревьюеру
    # как финальный, даже если провайдер вернул вызов инструмента.
    if result.tool_calls and not forced:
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
        if forced:
            logger.info(
                "Аналитик предоставил вынужденный финальный ответ без инструментов"
            )
        else:
            logger.info("Аналитик предоставил итоговый ответ")
        review_history.append(
            build_acl_message(
                VACANCY_AGENT_NAME, REVIEWER_NAME, "request", final_answer
            )
        )

    return {
        "messages": [assistant_msg],
        "input_tokens": response.input_tokens,
        "output_tokens": response.output_tokens,
        "price": response.price,
        "llm_elapsed_time": response.elapsed_ms,
        "analityc_iterations": state["analityc_iterations"] + 1,
        "analityc_answer": final_answer,
        "acl_history_review": review_history,
        "force_final_answer": forced,
        "final_answer_forced": bool(state.get("final_answer_forced")) or forced,
    }


def _build_system_prompt(with_review_history: bool, *, forced: bool = False) -> str:
    """System prompt агента: правила + инструкции на ревизию и финальный проход."""
    parts = [vacancy_agent_prompt]
    if with_review_history:
        parts.append(vacancy_agent_revision_prompt)
    if forced:
        parts.append(vacancy_agent_forced_final_prompt)
    return "\n\n".join(parts)
