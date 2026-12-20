"""Runtime приложения: MCP-сервер в отдельном процессе, клиент и tool-схемы."""

import asyncio
import logging
import multiprocessing as mp
import socket
from multiprocessing import Process

from hr_mas.config import MCP_CLIENT_HOST, MCP_SERVER_PORT, MCP_SERVER_URL
from mcp_server.client import MCPClient, mcp_tools_to_openai_chat_tools
from mcp_server.server import run_server

logger = logging.getLogger(__name__)

STARTUP_TIMEOUT_SEC = 30.0


class AppRuntime:
    """Держит MCP-процесс, клиента и OpenAI-совместимые схемы инструментов.

    Attributes:
        mcp_server_process: процесс с MCP-сервером (или ``None``, если сервер
            не запускался этим runtime).
        mcp_client: подключённый MCP-клиент (``None`` до ``start``).
        openai_tools: tool-схемы в формате OpenAI chat tools.
    """

    def __init__(self) -> None:
        self.mcp_server_process: Process | None = None
        self.mcp_client: MCPClient | None = None
        self.openai_tools: list[dict] = []

    async def start(self) -> None:
        """Запустить MCP-сервер, дождаться готовности, подключить клиент и тулы.

        Если порт сервера уже слушается (например, сервер запущен вручную),
        новый процесс не создаётся — используется существующий.

        Raises:
            RuntimeError: если сервер не поднялся за ``STARTUP_TIMEOUT_SEC``
                или подключение клиента не удалось.
        """
        if self.mcp_client is not None:
            return

        if await _port_is_open():
            logger.info(
                "MCP-сервер уже слушает %s:%s — использую его.",
                MCP_CLIENT_HOST,
                MCP_SERVER_PORT,
            )
        else:
            self._spawn_server()
            await self._wait_until_ready()

        client = MCPClient()
        try:
            await client.connect_to_server(MCP_SERVER_URL)
            self.mcp_client = client
            mcp_tools = await client.get_tools_list()
            self.openai_tools = mcp_tools_to_openai_chat_tools(mcp_tools.tools)
        except BaseException:
            self.stop()
            raise

    def stop(self) -> None:
        """Завершить MCP-сервер.

        Сначала освобождается клиентская сессия (если её можно закрыть
        синхронно), затем останавливается процесс сервера.
        """
        if self.mcp_client is not None:
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                # Синхронный контекст: закрываем сессию полностью.
                try:
                    asyncio.run(self.aclose())
                except Exception:  # pragma: no cover - best effort
                    self.mcp_client = None
            else:
                # Внутри работающего цикла закрыть стек нельзя — сессию
                # закроет aclose(). Сервер всё равно останавливаем.
                self.mcp_client = None

        process = self.mcp_server_process
        self.mcp_server_process = None
        if process is None:
            return
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)
        if process.is_alive():  # pragma: no cover - аварийная остановка
            process.kill()
            process.join(timeout=5)

    async def aclose(self) -> None:
        """Аккуратно закрыть MCP-клиент (вызывать перед ``stop`` в async-коде)."""
        client = self.mcp_client
        self.mcp_client = None
        if client is not None:
            try:
                await client.aclose()
            except Exception:  # pragma: no cover - best effort
                pass

    def _spawn_server(self) -> None:
        """Создать и запустить процесс MCP-сервера (spawn-контекст)."""
        ctx = mp.get_context("spawn")
        self.mcp_server_process = ctx.Process(target=run_server, daemon=True)
        self.mcp_server_process.start()

    async def _wait_until_ready(self) -> None:
        """Дождаться, пока MCP-сервер начнёт принимать TCP-соединения."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + STARTUP_TIMEOUT_SEC
        while loop.time() < deadline:
            if await _port_is_open():
                return
            process = self.mcp_server_process
            if process is not None and not process.is_alive():
                raise RuntimeError(
                    "MCP-сервер завершился при старте "
                    f"(exitcode={process.exitcode}). Проверьте mcp_server/server.py."
                )
            await asyncio.sleep(0.2)
        raise RuntimeError(
            f"MCP-сервер не поднялся за {STARTUP_TIMEOUT_SEC:.0f} с "
            f"({MCP_CLIENT_HOST}:{MCP_SERVER_PORT})."
        )


async def _port_is_open() -> bool:
    """Проверить, принимает ли порт TCP-соединения."""
    try:
        _, writer = await asyncio.wait_for(
            asyncio.open_connection(MCP_CLIENT_HOST, MCP_SERVER_PORT), timeout=0.5
        )
    except (OSError, asyncio.TimeoutError):
        return False
    writer.close()
    try:
        await writer.wait_closed()
    except OSError:  # pragma: no cover - соединение уже закрыто сервером
        pass
    return True


runtime = AppRuntime()
