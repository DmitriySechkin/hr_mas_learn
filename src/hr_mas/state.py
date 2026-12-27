"""Состояние графа и редьюсеры для накопления метрик."""

from typing import Annotated, Any, TypedDict

from langgraph.graph.message import add_messages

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
    # История диалога (краткосрочная память). Ноды возвращают только новые
    # сообщения, а add_messages дописывает их к уже накопленным.
    messages: Annotated[list[Any], add_messages]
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

    # ── Ветка проведения мок-собеседования ────────────────────────────
    requirements_iterations: int
    interview_brief: dict
    requirements: dict
    # 5 документов (title, url, content), отобранных веб-поиском для planner.
    question_documents: list[dict]
    questions_by_topic: list[dict]
    raw_questions: list[str]
    ranked_questions: list[dict]
    interview_plan: dict
    current_question_idx: int
    current_follow_up_idx: int
    last_question: str
    last_question_id: str
    last_question_topic: str
    last_is_follow_up: bool
    last_answer: str
    last_evaluation: dict
    # История ответов: словари с вопросом, ответом, флагом follow-up и оценкой.
    interview_answers: list[dict]
    interview_status: str
    final_report: dict
    session_id: str
    # Внутреннее решение коуча для условного перехода ветки.
    coach_action: str
