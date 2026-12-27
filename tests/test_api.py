"""Офлайн-проверки FastAPI-обёртки над графом."""

import sys
import unittest
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

ROOT_DIR = Path(__file__).resolve().parents[1]
for _path in (ROOT_DIR / "src", ROOT_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from fastapi.testclient import TestClient  # noqa: E402
from langgraph.graph import END, START, StateGraph  # noqa: E402
from langgraph.types import Command, interrupt  # noqa: E402

from hr_mas.api import INTERVIEW_MODEL_KEYS, create_app  # noqa: E402
from hr_mas.checkpoint import open_checkpointer  # noqa: E402
from hr_mas.state import AgentState  # noqa: E402


def snapshot(values=None, interrupts=(), next_nodes=()):
    """Минимальный аналог StateSnapshot."""
    return SimpleNamespace(
        values=values or {},
        interrupts=tuple(interrupts),
        next=tuple(next_nodes),
    )


def make_paused_snapshot(question="Первый вопрос"):
    return snapshot(
        values={
            "interview_status": "active",
            "current_question_idx": 0,
            "current_follow_up_idx": 0,
            "interview_plan": {"total_questions": 2},
            "interview_answers": [],
            "final_answer": "",
            "final_report": {},
        },
        interrupts=(
            SimpleNamespace(
                value={
                    "type": "interview_question",
                    "question": question,
                    "question_id": "q1",
                    "topic": "python",
                    "is_follow_up": False,
                    "question_idx": 0,
                    "follow_up_idx": 0,
                }
            ),
        ),
        next_nodes=("interviewer",),
    )


def make_incomplete_snapshot():
    """Сессия прервана внутри шага: checkpoint есть, interrupt ещё нет."""
    return snapshot(
        values={
            "interview_status": "active",
            "current_question_idx": 0,
            "current_follow_up_idx": 0,
            "interview_plan": {},
            "interview_answers": [],
            "final_answer": "",
            "final_report": {},
        },
        next_nodes=("requirements_agent",),
    )


def make_completed_snapshot():
    return snapshot(
        values={
            "interview_status": "completed",
            "current_question_idx": 1,
            "current_follow_up_idx": 0,
            "interview_plan": {"total_questions": 2},
            "interview_answers": [
                {
                    "question": "Первый вопрос",
                    "answer": "Мой ответ",
                    "evaluation": {"score": 5},
                }
            ],
            "final_answer": "Итоговый отчёт",
            "final_report": {
                "avg_score": 5.0,
                "total_answered": 1,
                "by_topic": {"python": 5.0},
            },
        }
    )


class FakeGraph:
    """Граф-заглушка: отдаёт заданные снимки и записывает вызовы."""

    def __init__(self):
        self.current = snapshot()
        self.queue = []
        self.state_calls = []
        self.invoke_calls = []
        self.invoke_error = None

    async def aget_state(self, config):
        self.state_calls.append(config)
        return self.current

    async def ainvoke(self, input_value, config):
        self.invoke_calls.append((input_value, config))
        if self.invoke_error is not None:
            raise self.invoke_error
        if self.queue:
            self.current = self.queue.pop(0)
        return self.current.values


class FakeCheckpointer:
    def __init__(self):
        self.deleted = []

    async def adelete_thread(self, thread_id):
        self.deleted.append(thread_id)


def make_client(graph, checkpointer=None):
    """Собрать TestClient с подменённым graph/checkpointer в lifespan."""
    @asynccontextmanager
    async def lifespan(application):
        application.state.graph = graph
        application.state.checkpointer = checkpointer or FakeCheckpointer()
        yield

    return TestClient(create_app(lifespan))


class ApiInterviewTest(unittest.TestCase):
    def test_start_returns_first_question_and_passes_initial_state(self):
        graph = FakeGraph()
        graph.queue = [make_paused_snapshot()]

        with make_client(graph) as client:
            response = client.post(
                "/interviews",
                json={
                    "query": "Проведи мок собеседование",
                    "models": {"router": "openai/gpt-4o-mini"},
                    "hitl_number": 2,
                },
            )

        self.assertEqual(response.status_code, 201)
        body = response.json()
        self.assertEqual(body["status"], "waiting_for_answer")
        self.assertEqual(body["question_text"], "Первый вопрос")
        self.assertEqual(body["question"]["type"], "interview_question")
        self.assertEqual(body["current_question_idx"], 0)
        self.assertEqual(body["questions_total"], 2)
        self.assertTrue(body["thread_id"])

        initial_state, config = graph.invoke_calls[0]
        self.assertEqual(initial_state["user_input"], "Проведи мок собеседование")
        self.assertEqual(
            initial_state["models"], {"router": "openai/gpt-4o-mini"}
        )
        self.assertEqual(initial_state["hitl_number"], 2)
        self.assertEqual(initial_state["messages"], [])
        self.assertEqual(
            config["configurable"]["thread_id"], body["thread_id"]
        )

    def test_start_expands_single_model_to_all_nodes(self):
        graph = FakeGraph()
        graph.queue = [make_paused_snapshot()]

        with make_client(graph) as client:
            response = client.post(
                "/interviews",
                json={
                    "query": "Проведи мок собеседование",
                    "model": "openai/gpt-4o-mini",
                },
            )

        self.assertEqual(response.status_code, 201)
        initial_state, _ = graph.invoke_calls[0]
        self.assertEqual(
            set(initial_state["models"]),
            set(INTERVIEW_MODEL_KEYS),
        )
        self.assertTrue(
            all(
                model == "openai/gpt-4o-mini"
                for model in initial_state["models"].values()
            )
        )

    def test_answer_resumes_graph_and_returns_report(self):
        graph = FakeGraph()
        graph.current = make_paused_snapshot()
        graph.queue = [make_completed_snapshot()]

        with make_client(graph) as client:
            response = client.post(
                "/interviews/session-1/answers",
                json={"answer": "Мой ответ"},
            )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "completed")
        self.assertEqual(body["final_answer"], "Итоговый отчёт")
        self.assertEqual(body["final_report"]["avg_score"], 5.0)
        self.assertEqual(len(body["answers"]), 1)

        command, config = graph.invoke_calls[0]
        self.assertIsInstance(command, Command)
        self.assertEqual(command.resume, "Мой ответ")
        self.assertEqual(config, {"configurable": {"thread_id": "session-1"}})

    def test_start_rejects_existing_thread(self):
        graph = FakeGraph()
        graph.current = make_paused_snapshot()

        with make_client(graph) as client:
            response = client.post(
                "/interviews",
                json={"query": "Повторить интервью", "thread_id": "existing"},
            )

        self.assertEqual(response.status_code, 409)
        self.assertIn("уже существует", response.json()["detail"])
        self.assertEqual(graph.invoke_calls, [])

    def test_start_error_exposes_generated_thread_id(self):
        graph = FakeGraph()
        graph.invoke_error = RuntimeError("boom")

        with make_client(graph) as client:
            response = client.post(
                "/interviews",
                json={"query": "Проведи мок собеседование"},
            )

        self.assertEqual(response.status_code, 500)
        thread_id = response.headers.get("X-Thread-ID")
        self.assertTrue(thread_id)
        self.assertIn(thread_id, response.json()["detail"])
        _, config = graph.invoke_calls[0]
        self.assertEqual(
            config["configurable"]["thread_id"],
            thread_id,
        )

    def test_get_interview_and_unknown_thread(self):
        graph = FakeGraph()
        graph.current = make_paused_snapshot()

        with make_client(graph) as client:
            found = client.get("/interviews/session-1")
            graph.current = snapshot()
            missing = client.get("/interviews/missing")

        self.assertEqual(found.status_code, 200)
        self.assertEqual(found.json()["question_text"], "Первый вопрос")
        self.assertEqual(missing.status_code, 404)

    def test_answer_without_interrupt_is_conflict(self):
        graph = FakeGraph()
        graph.current = make_completed_snapshot()

        with make_client(graph) as client:
            response = client.post(
                "/interviews/session-1/answers",
                json={"answer": "Поздний ответ"},
            )

        self.assertEqual(response.status_code, 409)
        self.assertEqual(graph.invoke_calls, [])

    def test_get_incomplete_session_reports_incomplete(self):
        graph = FakeGraph()
        graph.current = make_incomplete_snapshot()

        with make_client(graph) as client:
            response = client.get("/interviews/session-1")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "incomplete")
        self.assertEqual(body["next_nodes"], ["requirements_agent"])
        self.assertIsNone(body["question"])

    def test_resume_incomplete_session_continues_with_none(self):
        graph = FakeGraph()
        graph.current = make_incomplete_snapshot()
        graph.queue = [make_paused_snapshot()]

        with make_client(graph) as client:
            response = client.post("/interviews/session-1/resume")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "waiting_for_answer")
        self.assertEqual(response.json()["next_nodes"], ["interviewer"])
        input_value, config = graph.invoke_calls[0]
        self.assertIsNone(input_value)
        self.assertEqual(config, {"configurable": {"thread_id": "session-1"}})

    def test_resume_waiting_session_is_conflict(self):
        graph = FakeGraph()
        graph.current = make_paused_snapshot()

        with make_client(graph) as client:
            response = client.post("/interviews/session-1/resume")

        self.assertEqual(response.status_code, 409)
        self.assertIn("ожидает ответа", response.json()["detail"])
        self.assertEqual(graph.invoke_calls, [])

    def test_answer_on_incomplete_session_points_to_resume(self):
        graph = FakeGraph()
        graph.current = make_incomplete_snapshot()

        with make_client(graph) as client:
            response = client.post(
                "/interviews/session-1/answers",
                json={"answer": "Ответ"},
            )

        self.assertEqual(response.status_code, 409)
        self.assertIn("resume", response.json()["detail"])
        self.assertEqual(graph.invoke_calls, [])

    def test_delete_calls_checkpointer(self):
        graph = FakeGraph()
        checkpointer = FakeCheckpointer()

        with make_client(graph, checkpointer) as client:
            response = client.delete("/interviews/session-1")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"deleted": "session-1"})
        self.assertEqual(checkpointer.deleted, ["session-1"])

    def test_health_reports_ready_graph(self):
        graph = FakeGraph()
        with make_client(graph) as client:
            response = client.get("/health")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["graph_ready"])
        self.assertIn("sessions.db", body["sessions_db"])

    def test_resume_incomplete_real_graph_after_node_error(self):
        """Узел упал до interrupt: resume перезапускает его с checkpoint.

        thread_id не передан клиентом — сервер генерирует его сам и обязан
        вернуть, иначе сохранённую сессию нечем продолжить.
        """
        db_path = ROOT_DIR / "data" / f"test_api_resume_{uuid.uuid4().hex}.db"
        fail_step = {"value": True}

        @asynccontextmanager
        async def lifespan(application):
            async with open_checkpointer(db_path) as checkpointer:
                builder = StateGraph(AgentState)

                def prepare(state):
                    return {
                        "interview_status": "active",
                        "current_question_idx": 1,
                    }

                def step(state):
                    if fail_step["value"]:
                        raise RuntimeError("узел упал")
                    return {
                        "interview_status": "completed",
                        "final_answer": "Продолжено после ошибки",
                        "final_report": {"ok": True},
                    }

                builder.add_node("prepare", prepare)
                builder.add_node("step", step)
                builder.add_edge(START, "prepare")
                builder.add_edge("prepare", "step")
                builder.add_edge("step", END)
                application.state.graph = builder.compile(
                    checkpointer=checkpointer
                )
                application.state.checkpointer = checkpointer
                yield

        try:
            with TestClient(create_app(lifespan)) as client:
                start = client.post(
                    "/interviews",
                    json={"query": "Проведи интервью"},
                )
                self.assertEqual(start.status_code, 500)
                thread_id = start.headers.get("X-Thread-ID")
                self.assertTrue(thread_id)
                self.assertIn(thread_id, start.json()["detail"])

                state = client.get(f"/interviews/{thread_id}")
                self.assertEqual(state.status_code, 200)
                self.assertEqual(state.json()["status"], "incomplete")
                self.assertEqual(state.json()["next_nodes"], ["step"])
                self.assertEqual(
                    state.json()["current_question_idx"], 1
                )

                fail_step["value"] = False
                resumed = client.post(
                    f"/interviews/{thread_id}/resume"
                )
                self.assertEqual(resumed.status_code, 200)
                body = resumed.json()
                self.assertEqual(body["status"], "completed")
                self.assertEqual(
                    body["final_answer"], "Продолжено после ошибки"
                )
        finally:
            for suffix in ("", "-wal", "-shm"):
                Path(f"{db_path}{suffix}").unlink(missing_ok=True)

    def test_api_resumes_after_app_restart_with_real_checkpointer(self):
        """start → перезапуск приложения → answer через настоящий checkpointer."""
        db_path = ROOT_DIR / "data" / f"test_api_{uuid.uuid4().hex}.db"

        @asynccontextmanager
        async def lifespan(application):
            async with open_checkpointer(db_path) as checkpointer:
                builder = StateGraph(AgentState)

                def ask(state):
                    answer = interrupt(
                        {
                            "type": "interview_question",
                            "question": "Вопрос API?",
                            "question_id": "q1",
                            "question_idx": 0,
                        }
                    )
                    return {"last_answer": answer}

                def finish(state):
                    return {
                        "interview_status": "completed",
                        "final_answer": f"Ответ получен: {state['last_answer']}",
                        "final_report": {"answer": state["last_answer"]},
                    }

                builder.add_node("ask", ask)
                builder.add_node("finish", finish)
                builder.add_edge(START, "ask")
                builder.add_edge("ask", "finish")
                builder.add_edge("finish", END)
                application.state.graph = builder.compile(
                    checkpointer=checkpointer
                )
                application.state.checkpointer = checkpointer
                yield

        try:
            with TestClient(create_app(lifespan)) as client:
                start = client.post(
                    "/interviews",
                    json={"query": "Проведи интервью", "thread_id": "api-real"},
                )
                self.assertEqual(start.status_code, 201)
                self.assertEqual(
                    start.json()["status"], "waiting_for_answer"
                )
                self.assertEqual(
                    start.json()["question_text"], "Вопрос API?"
                )

            # Новый экземпляр приложения на той же SQLite-БД: пауза
            # должна сохраниться после перезапуска.
            with TestClient(create_app(lifespan)) as client:
                answer = client.post(
                    "/interviews/api-real/answers",
                    json={"answer": "42"},
                )
                self.assertEqual(answer.status_code, 200)
                body = answer.json()
                self.assertEqual(body["status"], "completed")
                self.assertEqual(body["final_answer"], "Ответ получен: 42")
                self.assertEqual(body["final_report"], {"answer": "42"})
        finally:
            for suffix in ("", "-wal", "-shm"):
                Path(f"{db_path}{suffix}").unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
