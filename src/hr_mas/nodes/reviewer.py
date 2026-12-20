"""Нода reviewer: проверка ответа аналитика по протоколу FIPA-ACL ``review``.

Ревьюер получает всю историю общения (``user`` → ``vacancy_agent`` →
``reviewer`` → …) в виде ``HumanMessage`` (пользователь) и ``AIMessage``
(агенты) и проверяет последний ответ аналитика. Обмен идёт только через
``acl_history_review``; ``messages``
и основной ``acl_history`` не используются. Никаких проверок по регулярным
выражениям: решение о полноте и технических деталях принимает только LLM.
"""

import logging

from langchain_core.messages import SystemMessage

from hr_mas.acl import (
    REVIEWER_NAME,
    VACANCY_AGENT_NAME,
    FipaACLProtoMsg,
    build_acl_message,
    to_agent_messages,
)
from hr_mas.config import DEFAULT_MODEL
from hr_mas.llm import LlmResponse, llm_call
from hr_mas.prompts import reviewer_prompt
from hr_mas.schemas import ReviewFormat
from hr_mas.state import AgentState

logger = logging.getLogger(__name__)


def reviewer(state: AgentState) -> dict:
    """Проверить последний ответ аналитика и ответить agree/refuse.

    Контекст собирается из всех сообщений ``acl_history_review`` (включая
    запрос пользователя): пользовательское сообщение идёт как
    ``HumanMessage``, ответы агентов — как ``AIMessage`` (вид
    ``«sender: content»``).

    Args:
        state: состояние графа (``acl_history_review``, ``models``).

    Returns:
        Обновления состояния: ``acl_history_review`` с новым сообщением,
        ``review_round``, ``review_verdict`` и метрики вызова LLM.
    """
    history: list[FipaACLProtoMsg] = list(state.get("acl_history_review") or [])
    dialog = [SystemMessage(content=reviewer_prompt), *to_agent_messages(history)]

    model = state.get("models", {}).get("reviewer", DEFAULT_MODEL)
    response: LlmResponse = llm_call(dialog, structure=ReviewFormat, model=model)

    review = _normalize_review(response.response)
    performative = "agree" if review["verdict"] == "approve" else "refuse"
    review_round = int(state.get("review_round") or 0) + 1

    message = build_acl_message(
        REVIEWER_NAME,
        VACANCY_AGENT_NAME,
        performative,
        _render_review_content(
            performative, review["issues"], review["suggestions"]
        ),
    )

    logger.info(
        "reviewer: %s (раунд %s, замечаний: %s)",
        performative,
        review_round,
        len(review["issues"]),
    )

    return {
        "acl_history_review": history + [message],
        "review_round": review_round,
        "review_verdict": review["verdict"],
        "input_tokens": response.input_tokens,
        "output_tokens": response.output_tokens,
        "price": response.price,
        "llm_elapsed_time": response.elapsed_ms,
    }


def _normalize_review(raw: object) -> dict:
    """Привести structured output ревьюера к вердикту и спискам замечаний."""
    data = raw if isinstance(raw, dict) else {}
    verdict = str(data.get("verdict") or "").strip().lower()
    return {
        "verdict": "approve" if verdict == "approve" else "revise",
        "issues": _text_list(data.get("issues")),
        "suggestions": _text_list(data.get("suggestions")),
    }


def _render_review_content(
    performative: str, issues: list[str], suggestions: list[str]
) -> str:
    """Собрать человекочитаемый ``content`` вердикта ревьюера."""
    if performative == "agree":
        return "Ответ одобрен: замечаний по полноте и техническим деталям нет."

    lines = ["Нужна доработка ответа."]
    if issues:
        lines.append("Замечания:")
        lines.extend(f"- {issue}" for issue in issues)
    else:
        lines.append("Ответ неполный или содержит технические детали.")
    if suggestions:
        lines.append("Что исправить:")
        lines.extend(f"- {suggestion}" for suggestion in suggestions)
    return "\n".join(lines)


def _text_list(value: object) -> list[str]:
    """Привести значение к списку непустых строк."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value if str(item).strip()]
    return [str(value)]
