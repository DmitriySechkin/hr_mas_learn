"""Нода-роутер: классификация интента и решение о необходимости уточнения."""

import logging

from hr_mas.config import DEFAULT_MODEL
from hr_mas.llm import LlmResponse, llm_call
from hr_mas.messages import to_openai_messages
from hr_mas.prompts import router_prompt
from hr_mas.schemas import RouterFormat, RouterType
from hr_mas.state import AgentState

logger = logging.getLogger(__name__)


def router(state: AgentState) -> dict:
    """Router: classify intent + decide HITL."""
    logger.info("Выполнение маршрутизации запроса")
    history = state.get("messages") or []
    # Первый вход: кладём запрос пользователя в краткосрочную память.
    # Повторный вход (после HITL) ничего не добавляет — история уже есть.
    new_messages = (
        [] if history else [{"role": "user", "content": state["user_input"]}]
    )
    context = to_openai_messages(history) or new_messages
    system = {"role": "system", "content": router_prompt}

    dialog = [
        system,
        *context,
    ]
    model = state.get("models", {}).get("router", DEFAULT_MODEL)

    result: LlmResponse = llm_call(dialog, structure=RouterFormat, model=model)
    query_type = result.response.get("query_type", "")
    logger.info("Запрос машрутизирован query_type: %s", query_type)

    return {
        "query_type": RouterType(query_type),
        "need_clarification": result.response.get("need_clarification", ""),
        "clarification_question": result.response.get("clarification_question", ""),
        "messages": new_messages,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "price": result.price,
        "llm_elapsed_time": result.elapsed_ms,
    }
