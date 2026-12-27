"""Нода reviewer: проверка ответа аналитика по протоколу FIPA-ACL ``review``.

Ревьюер получает всю историю общения (``user`` → ``vacancy_agent`` →
``reviewer`` → …) в виде dict-сообщений (пользователь — ``role="user"``,
агенты — ``role="assistant"``) и проверяет последний ответ аналитика. Обмен
агентов идёт только через ``acl_history_review`` (основной ``acl_history`` не
используется), а
исходные результаты инструментов из ``messages`` добавляются в system-промпт
как блок «Исходные данные инструментов» для сверки чисел и выводов. Никаких
проверок по регулярным выражениям: решение о полноте, технических деталях и
достоверности принимает только LLM.
"""

import logging

from hr_mas.acl import (
    REVIEWER_NAME,
    VACANCY_AGENT_NAME,
    FipaACLProtoMsg,
    build_acl_message,
    to_agent_messages,
)
from hr_mas.config import DEFAULT_MODEL
from hr_mas.evidence import build_evidence
from hr_mas.llm import LlmResponse, llm_call
from hr_mas.messages import to_openai_messages
from hr_mas.prompts import reviewer_prompt
from hr_mas.schemas import ReviewFormat
from hr_mas.state import (
    COMPLETION_STATUS_APPROVED,
    COMPLETION_STATUS_REJECTED,
    AgentState,
)

logger = logging.getLogger(__name__)


def reviewer(state: AgentState) -> dict:
    """Проверить последний ответ аналитика и ответить agree/refuse.

    Контекст собирается из всех сообщений ``acl_history_review`` (включая
    запрос пользователя): пользовательское сообщение идёт с
    ``role="user"``, ответы агентов — с ``role="assistant"`` (вид
    ``«sender: content»``).

    Args:
        state: состояние графа (``acl_history_review``, ``models`` и
            ``messages`` с результатами инструментов).

    Returns:
        Обновления состояния: ``acl_history_review`` с новым сообщением,
        ``review_round``, ``review_verdict``, ``completion_status`` и метрики
        вызова LLM.
    """
    logger.info("Вызвана нода: reviewer")
    history: list[FipaACLProtoMsg] = list(state.get("acl_history_review") or [])
    # Ревьюер сверяет числа и выводы аналитика с первичными результатами
    # инструментов. Блок добавляется в system-сообщение, не меняя протокол
    # acl_history_review: сообщения FIPA-ACL остаются только в истории ревью.
    evidence = build_evidence(to_openai_messages(state.get("messages")))
    dialog = [
        {"role": "system", "content": f"{reviewer_prompt}\n\n{evidence}"},
        *to_agent_messages(history),
    ]

    model = state.get("models", {}).get("reviewer", DEFAULT_MODEL)
    response: LlmResponse = llm_call(dialog, structure=ReviewFormat, model=model)

    review = _normalize_review(response.response)
    performative = "agree" if review["verdict"] == "approve" else "refuse"
    completion_status = (
        COMPLETION_STATUS_APPROVED
        if performative == "agree"
        else COMPLETION_STATUS_REJECTED
    )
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
        "completion_status": completion_status,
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
        return (
            "Ответ одобрен: замечаний по полноте, техническим деталям "
            "и достоверности нет."
        )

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
