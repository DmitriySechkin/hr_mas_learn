"""Нода HITL: уточняющий вопрос пользователю через interrupt."""

import logging

from langgraph.types import interrupt

from hr_mas.interaction import INTERRUPT_TYPE_CLARIFICATION
from hr_mas.state import AgentState

logger = logging.getLogger(__name__)


def hitl_feedback(state: AgentState) -> dict:
    """Приостановить граф с уточняющим вопросом и добавить ответ в историю."""
    logger.info("Вызвана нода: hitl_feedback")
    question = state.get("clarification_question") or "Уточните запрос:"

    logger.info("\n%s", question)
    clarification = interrupt(
        {
            "type": INTERRUPT_TYPE_CLARIFICATION,
            "question": question,
        }
    )
    clarification = "" if clarification is None else str(clarification)

    return {
        "messages": [
            {"role": "assistant", "content": question},
            {"role": "user", "content": clarification},
        ],
        "need_clarification": False,
        "hitl_number": state["hitl_number"] - 1,
    }
