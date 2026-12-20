"""MCP-клиент и конвертация MCP-тулов в формат OpenAI chat tools."""

import copy
import logging
import re
from contextlib import AsyncExitStack

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

logger = logging.getLogger(__name__)


class MCPClient:
    """Обёртка над MCP-сессией: подключение, список тулов, вызов тула."""

    def __init__(self):
        self.exit_stack = AsyncExitStack()
        self.session = None

    async def connect_to_server(self, server_url, headers=None, auth=None):
        """Подключиться к MCP-серверу и инициализировать сессию.

        Args:
            server_url: URL MCP-эндпоинта (например, ``http://127.0.0.1:8801/mcp``).
            headers: дополнительные HTTP-заголовки.
            auth: объект авторизации httpx.
        """
        transport_ctx = await self.exit_stack.enter_async_context(
            streamablehttp_client(url=server_url, headers=headers, auth=auth)
        )
        read_stream, write_stream, _ = transport_ctx

        self.session = await self.exit_stack.enter_async_context(
            ClientSession(read_stream, write_stream)
        )
        await self.session.initialize()

        tools = await self.session.list_tools()
        logger.info("Connected. Tools: %s", [t.name for t in tools.tools])

    async def get_tools_list(self):
        """Вернуть ответ ``list_tools`` (у него есть атрибут ``.tools``)."""
        tools_resp = await self.session.list_tools()
        return tools_resp

    async def call_mcp_tool(self, name, arguments):
        """Вызвать MCP-тул и вернуть список его content-блоков."""
        result = await self.session.call_tool(name, arguments=arguments)
        return result.content

    async def aclose(self):
        """Закрыть MCP-сессию и транспорт."""
        await self.exit_stack.aclose()


def _get(tool, key, default=None):
    """Достать поле тула из dict или pydantic-объекта."""
    if isinstance(tool, dict):
        return tool.get(key, default)
    return getattr(tool, key, default)


def _sanitize_function_name(name):
    """Привести имя тула к допустимому имени функции OpenAI (до 64 символов)."""
    if not name:
        return "tool"
    name = re.sub(r"[^a-zA-Z0-9_]", "_", name)
    return name[:64] or "tool"


def mcp_tool_to_openai_chat_tool(mcp_tool):
    """Сконвертировать один MCP-тул в OpenAI chat tool-схему."""
    name = _sanitize_function_name(_get(mcp_tool, "name", "tool"))
    description = _get(mcp_tool, "description") or _get(mcp_tool, "title") or ""

    input_schema = _get(mcp_tool, "inputSchema") or {}
    if not isinstance(input_schema, dict):
        input_schema = {}

    if "type" not in input_schema:
        input_schema = {"type": "object", "properties": {**input_schema}}

    parameters = copy.deepcopy(input_schema)

    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters,
        },
    }


def mcp_tools_to_openai_chat_tools(mcp_tools):
    """Сконвертировать список MCP-тулов в список OpenAI chat tools."""
    return [mcp_tool_to_openai_chat_tool(t) for t in mcp_tools]
