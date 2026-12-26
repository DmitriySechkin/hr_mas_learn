"""Состояние графа и редьюсеры для накопления метрик."""

from typing import Annotated, TypedDict

from hr_mas.acl import FipaACLProtoMsg
from hr_mas.schemas import RouterType

# Явный итоговый статус ответа: одобрен ревьюером или отклонён им.
COMPLETION_STATUS_APPROVED = "approved"
COMPLETION_STATUS_REJECTED = "rejected"


def add_reducer(left, right):
    """Сложить значения из параллельных ветвей графа (токены, цена, время)."""
    return left + right


class AgentState(TypedDict):
    """Состояние HR-агента, разделяемое нодами графа."""

    user_input: str
    messages: list[dict]
    need_clarification: bool
    clarification_question: str
    query_type: RouterType
    hitl_number: int
    input_tokens: Annotated[int, add_reducer]
    output_tokens: Annotated[int, add_reducer]
    price: Annotated[float, add_reducer]
    llm_elapsed_time: Annotated[int, add_reducer]
    analityc_answer: str
    analityc_iterations: int
    tool_trace: list[str]
    models: dict[str, str]

    # ── Ревью ответа по FIPA-ACL (protocol=review) ───────────────────
    # Отдельная история: основной acl_history (если появится) не трогаем.
    acl_history_review: list[FipaACLProtoMsg]
    review_round: int
    review_verdict: str

    # ── Финальный проход без инструментов и явный статус завершения ──
    # force_final_answer — управляющий флаг: инструменты запрещены.
    # final_answer_forced — итоговый признак, что ответ получен вынужденно.
    force_final_answer: bool
    final_answer_forced: bool
    completion_status: str
