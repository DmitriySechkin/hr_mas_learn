"""Состояние графа и редьюсеры для накопления метрик."""

from typing import Annotated, TypedDict

from hr_mas.acl import FipaACLProtoMsg
from hr_mas.schemas import RouterType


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
