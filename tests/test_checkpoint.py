"""Офлайн-проверки checkpointer: снимки состояний пишутся в SQLite."""

import asyncio
import sqlite3
import sys
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parents[1]
for _path in (ROOT_DIR / "src", ROOT_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from hr_mas.checkpoint import open_checkpointer  # noqa: E402
from hr_mas.graph import build_graph  # noqa: E402
from hr_mas.llm import LlmResponse  # noqa: E402
from hr_mas.nodes.interview import (  # noqa: E402
    SESSIONS_DB_PATH as INTERVIEW_DB_PATH,
)
from hr_mas.storage import SESSIONS_DB_PATH  # noqa: E402


class FakeRuntime:
    """Runtime-заглушка: графу нужны только openai_tools и mcp_client."""

    openai_tools: list = []
    mcp_client = None


def make_state() -> dict:
    """Минимальное состояние для прохода router → smalltalk."""
    return {
        "user_input": "Привет",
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
        "models": {"router": "fake-router"},
    }


def fake_router(dialog, **kwargs) -> LlmResponse:
    """Router без сети: запрос вне тематик → ветка smalltalk."""
    return LlmResponse(
        response={
            "query_type": "hitl",
            "need_clarification": False,
            "clarification_question": "",
        },
        elapsed_ms=1,
        input_tokens=10,
        output_tokens=5,
        price=0.0001,
    )


class GraphCheckpointerTest(unittest.TestCase):
    """build_graph сохраняет снимки состояния через AsyncSqliteSaver."""

    def test_checkpointer_and_sessions_share_one_db(self):
        self.assertEqual(INTERVIEW_DB_PATH, SESSIONS_DB_PATH)
        self.assertEqual(SESSIONS_DB_PATH, Path("data/sessions.db"))

    def test_graph_saves_state_snapshots_to_sqlite(self):
        db_path = ROOT_DIR / "data" / f"test_checkpoints_{uuid.uuid4().hex}.db"
        thread_id = "test-thread"
        config = {"configurable": {"thread_id": thread_id}}

        async def scenario():
            async with open_checkpointer(db_path) as checkpointer:
                graph = build_graph(FakeRuntime(), checkpointer)
                with patch("hr_mas.nodes.router.llm_call", fake_router):
                    final = await graph.ainvoke(make_state(), config)
                snapshot = await graph.aget_state(config)
                return final, snapshot

        try:
            final, snapshot = asyncio.run(scenario())
            connection = sqlite3.connect(db_path)
            try:
                checkpoints = connection.execute(
                    "SELECT thread_id, COUNT(*) FROM checkpoints "
                    "GROUP BY thread_id"
                ).fetchall()
                writes = connection.execute(
                    "SELECT COUNT(*) FROM writes"
                ).fetchone()[0]
            finally:
                connection.close()
        finally:
            # AsyncSqliteSaver включает WAL — убираем и его служебные файлы.
            for suffix in ("", "-wal", "-shm"):
                Path(f"{db_path}{suffix}").unlink(missing_ok=True)

        self.assertTrue(final["final_answer"])
        self.assertEqual(snapshot.values["final_answer"], final["final_answer"])
        self.assertEqual(len(checkpoints), 1)
        self.assertEqual(checkpoints[0][0], thread_id)
        self.assertGreaterEqual(checkpoints[0][1], 1)
        self.assertGreaterEqual(writes, 1)


if __name__ == "__main__":
    unittest.main()
