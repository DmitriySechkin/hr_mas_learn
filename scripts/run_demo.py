"""CLI-демо: запуск MCP-сервера, сборка графа, один запрос к агенту.

Запуск из корня проекта::

    uv run python -m scripts.run_demo
"""

import asyncio
import logging
import sys
import uuid
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
for _path in (ROOT_DIR / "src", ROOT_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

# Консоль Windows может не уметь печатать «→»/«❌» — не падаем на этом.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")

from hr_mas.checkpoint import open_checkpointer  # noqa: E402
from hr_mas.graph import build_graph  # noqa: E402
from hr_mas.interaction import run_interactive  # noqa: E402
from hr_mas.logging_config import configure_logging  # noqa: E402
from hr_mas.runtime import runtime  # noqa: E402

logger = logging.getLogger(__name__)


async def main() -> None:
    """Поднять runtime, выполнить один запрос и залогировать ответ."""
    configure_logging()
    await runtime.start()
    try:
        initial_state = {
            "user_input": "Какие зарплаты в среднем в категории it разработки в Москве?",
            "messages": [],
            "need_clarification": False,
            "clarification_question": "",
            "query_type": None,
            "hitl_number": -1,
            "input_tokens": 0,
            "output_tokens": 0,
            "price": 0.0,
            "llm_elapsed_time": 0,
            "final_answer": "",
            "analityc_iterations": 0,
            "tool_trace": [],
            "models": {
                "router": "gpt-4o-mini",
                "vacancy_agent": "gpt-5.1",
                "reviewer": "gpt-4o-mini",
            },
            "acl_history_review": [],
            "review_round": 0,
            "review_verdict": "",
            "force_final_answer": False,
            "final_answer_forced": False,
            "completion_status": "",
        }
        config = {"configurable": {"thread_id": uuid.uuid4().hex}}
        async with open_checkpointer() as checkpointer:
            graph = build_graph(runtime, checkpointer)
            final = await run_interactive(graph, initial_state, config)
        logger.info("%s", final["final_answer"])
        logger.info("tools: %s", final["tool_trace"])
        logger.info(
            "status: %s (forced final: %s, review: %s)",
            final.get("completion_status"),
            final.get("final_answer_forced"),
            final.get("review_verdict"),
        )
    finally:
        await runtime.aclose()
        runtime.stop()


if __name__ == "__main__":
    asyncio.run(main())
