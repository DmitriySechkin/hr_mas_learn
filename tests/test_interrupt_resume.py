"""Офлайн-проверки HITL через interrupt/Command и run_interactive."""

import asyncio
import sys
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parents[1]
for _path in (ROOT_DIR / "src", ROOT_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from langgraph.types import Command  # noqa: E402

from hr_mas.checkpoint import open_checkpointer  # noqa: E402
from hr_mas.graph import build_graph  # noqa: E402
from hr_mas.interaction import (  # noqa: E402
    INTERRUPT_TYPE_CLARIFICATION,
    INTERRUPT_TYPE_INTERVIEW_QUESTION,
    interrupt_question,
    read_interrupt_answer,
    run_interactive,
)
from hr_mas.llm import LlmResponse  # noqa: E402
from hr_mas.messages import to_openai_messages  # noqa: E402
from hr_mas.schemas import RouterType  # noqa: E402

SMALLTALK_PART = "HR-ассистент"


class FakeRuntime:
    """Runtime-заглушка: openai_tools и mcp_client нужны только замыканиям."""

    openai_tools: list = []
    mcp_client = None


def llm_response(response: dict) -> LlmResponse:
    return LlmResponse(
        response=response,
        elapsed_ms=1,
        input_tokens=10,
        output_tokens=5,
        price=0.0001,
    )


def make_state(query: str = "Проведи мок собеседование") -> dict:
    """Минимальное начальное состояние для проверки HITL."""
    return {
        "user_input": query,
        "messages": [],
        "need_clarification": False,
        "clarification_question": "",
        "query_type": None,
        "hitl_number": 3,
        "input_tokens": 0,
        "output_tokens": 0,
        "price": 0.0,
        "llm_elapsed_time": 0,
        "final_answer": "",
        "analityc_iterations": 0,
        "tool_trace": [],
        "models": {"router": "fake-router"},
    }


def _content(message) -> str:
    return to_openai_messages([message])[0].get("content") or ""


class InteractionHelpersTest(unittest.TestCase):
    def test_interrupt_question_reads_payload_question(self):
        self.assertEqual(
            interrupt_question(
                {"type": INTERRUPT_TYPE_CLARIFICATION, "question": "Какой город?"}
            ),
            "Какой город?",
        )
        self.assertEqual(interrupt_question("Просто строка"), "Просто строка")

    def test_read_interrupt_answer_shows_question_in_input_prompt(self):
        with patch("builtins.input", return_value="Москва") as mock_input:
            answer = read_interrupt_answer({"question": "Какой город?"})

        self.assertEqual(answer, "Москва")
        mock_input.assert_called_once_with("Какой город?\n> ")

    def test_read_interrupt_answer_returns_stub_without_stdin(self):
        with patch("builtins.input", side_effect=EOFError):
            self.assertEqual(
                read_interrupt_answer({"question": "Какой город?"}),
                "Заглушка ответа",
            )


class HitlInterruptResumeTest(unittest.TestCase):
    """Роутер задаёт уточнение, граф встаёт на interrupt и продолжается."""

    def _run_scenario(self, mode: str):
        db_path = ROOT_DIR / "data" / f"test_interrupt_{uuid.uuid4().hex}.db"
        config = {"configurable": {"thread_id": f"thread-{uuid.uuid4().hex}"}}
        calls = {"router": 0, "ask": 0}

        def fake_router(dialog, **kwargs):
            calls["router"] += 1
            if calls["router"] == 1:
                return llm_response(
                    {
                        "query_type": "interview",
                        "need_clarification": True,
                        "clarification_question": (
                            "На какую специальность и уровень?"
                        ),
                    }
                )
            return llm_response(
                {
                    "query_type": "hitl",
                    "need_clarification": False,
                    "clarification_question": "",
                }
            )

        def ask(payload):
            calls["ask"] += 1
            self.assertEqual(payload["type"], INTERRUPT_TYPE_CLARIFICATION)
            self.assertEqual(
                payload["question"],
                "На какую специальность и уровень?",
            )
            return "Python, middle"

        async def scenario():
            with patch("hr_mas.nodes.router.llm_call", fake_router):
                if mode == "restart":
                    # Закрываем соединение и граф, как при перезапуске
                    # ноутбука/процесса, затем возобновляем по тому же
                    # thread_id из data/sessions.db.
                    async with open_checkpointer(db_path) as checkpointer:
                        graph = build_graph(FakeRuntime(), checkpointer)
                        await graph.ainvoke(make_state(), config)
                    async with open_checkpointer(db_path) as checkpointer:
                        graph = build_graph(FakeRuntime(), checkpointer)
                        return await run_interactive(
                            graph, make_state(), config, ask=ask
                        )
                async with open_checkpointer(db_path) as checkpointer:
                    graph = build_graph(FakeRuntime(), checkpointer)
                    if mode == "command":
                        await graph.ainvoke(make_state(), config)
                        snapshot = await graph.aget_state(config)
                        self.assertEqual(snapshot.next, ("hitl_feedback",))
                        self.assertEqual(
                            snapshot.interrupts[0].value["type"],
                            INTERRUPT_TYPE_CLARIFICATION,
                        )
                        return await graph.ainvoke(
                            Command(resume="Python, middle"), config
                        )
                    if mode == "interactive_pending":
                        await graph.ainvoke(make_state(), config)
                        return await run_interactive(
                            graph, make_state(), config, ask=ask
                        )
                    return await run_interactive(
                        graph, make_state(), config, ask=ask
                    )

        try:
            with patch("builtins.input") as mock_input:
                final = asyncio.run(scenario())
            mock_input.assert_not_called()
        finally:
            for suffix in ("", "-wal", "-shm"):
                Path(f"{db_path}{suffix}").unlink(missing_ok=True)

        self.assertIn(SMALLTALK_PART, final["final_answer"])
        self.assertFalse(final["need_clarification"])
        self.assertEqual(final["hitl_number"], 2)
        contents = [_content(message) for message in final["messages"]]
        self.assertIn("На какую специальность и уровень?", contents)
        self.assertIn("Python, middle", contents)
        self.assertEqual(calls["router"], 2)
        return final, calls

    def test_command_resume_continues_hitl_node(self):
        self._run_scenario("command")

    def test_run_interactive_answers_hitl(self):
        _, calls = self._run_scenario("interactive_fresh")
        self.assertEqual(calls["ask"], 1)

    def test_run_interactive_detects_pending_interrupt(self):
        """Повторный вызов с initial_state не начинает граф с START."""
        _, calls = self._run_scenario("interactive_pending")
        self.assertEqual(calls["ask"], 1)
        self.assertEqual(calls["router"], 2)

    def test_run_interactive_resumes_after_reopen(self):
        """После перезапуска процесса пауза читается из SQLite."""
        _, calls = self._run_scenario("restart")
        self.assertEqual(calls["ask"], 1)
        self.assertEqual(calls["router"], 2)


class InterviewResumeTest(unittest.TestCase):
    """Интервью продолжается с текущего вопроса, не проходя ветку заново."""

    def test_interview_resumes_from_saved_question_and_index(self):
        db_path = ROOT_DIR / "data" / f"test_interview_{uuid.uuid4().hex}.db"
        config = {"configurable": {"thread_id": f"thread-{uuid.uuid4().hex}"}}
        calls = {
            "router": 0,
            "requirements_agent": 0,
            "requirements_finalize": 0,
            "questions_loader": 0,
            "questions_planner": 0,
        }

        def fake_router(state):
            calls["router"] += 1
            return {
                "query_type": RouterType.interview,
                "need_clarification": False,
                "clarification_question": "",
                "messages": [],
            }

        requirements = {
            "role": "Python-разработчик",
            "level": "middle",
            "skills": ["asyncio"],
            "topics": ["A", "B"],
        }

        def fake_requirements_agent(state, tools):
            calls["requirements_agent"] += 1
            return {"requirements": requirements}

        def fake_requirements_finalize(state):
            calls["requirements_finalize"] += 1
            return {
                "requirements": requirements,
                "interview_brief": {
                    "role": "Python-разработчик",
                    "level": "middle",
                    "total_questions": 2,
                },
            }

        async def fake_questions_loader(state, mcp_client):
            calls["questions_loader"] += 1
            return {"question_documents": []}

        def fake_questions_planner(state):
            calls["questions_planner"] += 1
            plan = {
                "questions": [
                    {
                        "question_id": "q1",
                        "text": "Первый вопрос",
                        "topic": "A",
                    },
                    {
                        "question_id": "q2",
                        "text": "Второй вопрос",
                        "topic": "B",
                    },
                ],
                "total_questions": 2,
                "questions_source": "requirements",
                "freshness_note": "",
            }
            return {
                "interview_plan": plan,
                "questions_by_topic": [
                    {
                        "topic": "A",
                        "questions": [
                            {
                                "question_id": "q1",
                                "text": "Первый вопрос",
                                "topic": "A",
                            }
                        ],
                    },
                    {
                        "topic": "B",
                        "questions": [
                            {
                                "question_id": "q2",
                                "text": "Второй вопрос",
                                "topic": "B",
                            }
                        ],
                    },
                ],
                "ranked_questions": [
                    {"text": "Первый вопрос", "topic": "A"},
                    {"text": "Второй вопрос", "topic": "B"},
                ],
                "raw_questions": ["Первый вопрос", "Второй вопрос"],
                "current_question_idx": 0,
                "current_follow_up_idx": 0,
            }

        def fake_answer_evaluator(state):
            return {"last_evaluation": {"needs_follow_up": False}}

        def fake_final_report(state):
            return {
                "final_report": {"avg_score": 5.0},
                "final_answer": "Итог интервью",
            }

        def fake_session_save(state):
            return {}

        async def scenario():
            async with open_checkpointer(db_path) as checkpointer:
                with (
                    patch("hr_mas.graph.router", fake_router),
                    patch("hr_mas.graph.requirements_agent", fake_requirements_agent),
                    patch("hr_mas.graph.requirements_finalize", fake_requirements_finalize),
                    patch("hr_mas.graph.questions_loader", fake_questions_loader),
                    patch("hr_mas.graph.questions_planner", fake_questions_planner),
                    patch("hr_mas.graph.answer_evaluator", fake_answer_evaluator),
                    patch("hr_mas.graph.final_report", fake_final_report),
                    patch("hr_mas.graph.session_save", fake_session_save),
                ):
                    graph = build_graph(FakeRuntime(), checkpointer)
                    await graph.ainvoke(make_state(), config)
                    first = await graph.aget_state(config)
                    self.assertEqual(first.next, ("interviewer",))
                    self.assertEqual(
                        first.values["last_question"], "Первый вопрос"
                    )
                    self.assertEqual(first.values["current_question_idx"], 0)
                    self.assertEqual(
                        first.interrupts[0].value["type"],
                        INTERRUPT_TYPE_INTERVIEW_QUESTION,
                    )
                    self.assertEqual(
                        first.interrupts[0].value["question"],
                        "Первый вопрос",
                    )
                    self.assertEqual(first.interrupts[0].value["question_idx"], 0)

                    await graph.ainvoke(Command(resume="Ответ 1"), config)
                    second = await graph.aget_state(config)
                    self.assertEqual(second.next, ("interviewer",))
                    self.assertEqual(
                        second.values["last_question"], "Второй вопрос"
                    )
                    self.assertEqual(second.values["current_question_idx"], 1)
                    self.assertEqual(
                        second.interrupts[0].value["question"],
                        "Второй вопрос",
                    )
                    self.assertEqual(second.interrupts[0].value["question_idx"], 1)
                    answered = [
                        _content(message) for message in second.values["messages"]
                    ]
                    self.assertIn("Первый вопрос", answered)
                    self.assertIn("Ответ 1", answered)

                    final = await graph.ainvoke(
                        Command(resume="Ответ 2"), config
                    )
                    final_snapshot = await graph.aget_state(config)
                    self.assertEqual(final_snapshot.next, ())
                    self.assertEqual(final_snapshot.interrupts, ())
                    return final

        try:
            final = asyncio.run(scenario())
        finally:
            for suffix in ("", "-wal", "-shm"):
                Path(f"{db_path}{suffix}").unlink(missing_ok=True)

        self.assertEqual(final["final_answer"], "Итог интервью")
        # Ветка пройдена один раз: повторных запусков router/планировщика нет.
        self.assertEqual(
            calls,
            {
                "router": 1,
                "requirements_agent": 1,
                "requirements_finalize": 1,
                "questions_loader": 1,
                "questions_planner": 1,
            },
        )


if __name__ == "__main__":
    unittest.main()
