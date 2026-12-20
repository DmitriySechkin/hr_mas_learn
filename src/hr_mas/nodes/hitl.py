"""Нода HITL: уточняющий вопрос пользователю в консоли."""

import logging

from langchain_core.messages import AIMessage, HumanMessage

from hr_mas.state import AgentState

logger = logging.getLogger(__name__)


def hitl_feedback(state: AgentState) -> dict:
    """Задать пользователю уточняющий вопрос и добавить ответ в историю."""
    question = state.get("clarification_question") or "Уточните запрос:"

    logger.info("\n%s", question)
    clarification = input("> ")

    return {
        "messages": state["messages"]
        + [
            AIMessage(content=question),
            HumanMessage(content=clarification),
        ],
        "need_clarification": False,
        "hitl_number": state["hitl_number"] - 1,
    }
