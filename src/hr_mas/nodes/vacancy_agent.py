"""Нода vacancy-агента: LLM с MCP-инструментами SuperJob."""

import logging

from langchain_core.messages import HumanMessage, SystemMessage

from hr_mas.config import DEFAULT_MODEL
from hr_mas.llm import LlmResponse, llm_call
from hr_mas.prompts import vacancy_agent_prompt
from hr_mas.state import AgentState

logger = logging.getLogger(__name__)


def vacancy_agent(state: AgentState, openai_tools: list[dict]) -> dict:
    """LLM-агент. Сам решает, какие тулы и сколько раз вызывать."""
    system = SystemMessage(content=vacancy_agent_prompt)

    context = state["messages"] or [HumanMessage(content=state["user_input"])]

    dialog = [
        system,
        *context,
    ]
    model = state.get("models", {}).get("vacancy_agent", DEFAULT_MODEL)
    response: LlmResponse = llm_call(dialog, tools=openai_tools, model=model)
    result = response.response

    assistant_msg: dict = {"role": "assistant", "content": result.content or ""}

    final_answer = "Не удалось получить ответ агента!"

    if result.tool_calls:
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
        final_answer = result.content
        logger.info("Аналитик предоставил итоговый ответ")

    return {
        "messages": state["messages"] + [assistant_msg],
        "input_tokens": response.input_tokens,
        "output_tokens": response.output_tokens,
        "price": response.price,
        "llm_elapsed_time": response.elapsed_ms,
        "analityc_iterations": state["analityc_iterations"] + 1,
        "analityc_answer": final_answer,
    }
