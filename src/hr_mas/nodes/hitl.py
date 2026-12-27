"""Нода HITL: уточняющий вопрос пользователю в консоли."""

import logging

from hr_mas.state import AgentState

logger = logging.getLogger(__name__)


def hitl_feedback(state: AgentState) -> dict:
    """Задать пользователю уточняющий вопрос и добавить ответ в историю."""
    logger.info("Вызвана нода: hitl_feedback")
    question = state.get("clarification_question") or "Уточните запрос:"

    logger.info("\n%s", question)
    # Вопрос передаётся в prompt input(), чтобы его было видно в форме ввода.
    clarification = input(f"{question}\n> ")

    return {
        "messages": [
            {"role": "assistant", "content": question},
            {"role": "user", "content": clarification},
        ],
        "need_clarification": False,
        "hitl_number": state["hitl_number"] - 1,
    }
