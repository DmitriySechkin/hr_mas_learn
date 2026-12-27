"""Нода выполнения tool_calls через MCP-клиент."""

import json
import logging

from hr_mas.messages import to_openai_messages
from hr_mas.state import AgentState

logger = logging.getLogger(__name__)


def _content_to_str(result) -> str:
    """MCP возвращает list[Content] — склеиваем в одну строку."""
    if isinstance(result, list):
        parts = []
        for item in result:
            if hasattr(item, "text"):
                parts.append(item.text)
            elif isinstance(item, dict) and "text" in item:
                parts.append(item["text"])
            else:
                parts.append(str(item))
        return "\n".join(parts)
    if hasattr(result, "text"):
        return result.text
    return str(result)


async def vacancy_tools(state: AgentState, mcp_client) -> dict:
    """Выполняет tool_calls из последнего assistant-сообщения."""
    logger.info("Вызвана нода: vacancy_tools")
    last_msg = to_openai_messages(state.get("messages"))[-1]
    tool_calls = last_msg.get("tool_calls") or []
    new_messages: list[dict] = []
    tool_trace: list[str] = []

    for tc in tool_calls:
        name = tc["function"]["name"]
        tool_trace.append(name)

        try:
            args = json.loads(tc["function"]["arguments"])
        except json.JSONDecodeError:
            args = {}

        logger.info("Вызов инстурмента - %s(%s)", name, args)

        try:
            result = await mcp_client.call_mcp_tool(name, args)
            content_str = _content_to_str(result)
        except Exception as e:
            content_str = json.dumps({"error": str(e)}, ensure_ascii=False)
            logger.error("ОШИБКА при вызове инструмента %s: %s", name, e)

        logger.info("   → %s...", content_str[:200])

        new_messages.append(
            {
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": content_str,
            }
        )

    tool_trace_new = list(state.get("tool_trace") or [])
    tool_trace_new.extend(tool_trace)

    return {
        "messages": new_messages,
        "tool_trace": tool_trace_new,
    }
