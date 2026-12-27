"""Преобразование истории сообщений состояния в формат OpenAI."""

from typing import Any

from langchain_core.messages import convert_to_openai_messages


def to_openai_messages(messages: list[Any] | None) -> list[dict]:
    """Преобразовать сообщения состояния в dict-сообщения OpenAI.

    После редьюсера ``add_messages`` в ``AgentState.messages`` лежат
    объекты LangChain (``HumanMessage``, ``AIMessage``, ``ToolMessage``).
    ``llm_call`` и ноды работают с dict-форматом, поэтому историю нужно
    приводить к нему. Dict-сообщения (например, в юнит-тестах без графа)
    функция оставляет как есть.

    Args:
        messages: история из ``AgentState.messages``.

    Returns:
        Список сообщений в формате OpenAI.
    """
    if not messages:
        return []
    return convert_to_openai_messages(messages)
