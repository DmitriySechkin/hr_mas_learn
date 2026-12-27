"""Офлайн-тесты final_report и session_save."""

import json
import sqlite3
import sys
import unittest
import uuid
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parents[1]
for _path in (ROOT_DIR / "src", ROOT_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from hr_mas.llm import LlmResponse  # noqa: E402
from hr_mas.nodes.interview import final_report, session_save  # noqa: E402
from hr_mas.schemas import FinalReport  # noqa: E402


ANSWERS = [
    {
        "question_id": "q1",
        "question": "Первый вопрос",
        "answer": "Первый ответ",
        "is_follow_up": False,
        "topic": "A",
        "follow_up_idx": 0,
        "evaluation": {
            "score": 4,
            "confidence": "high",
            "strengths": ["Сильная сторона 1"],
            "gaps": ["Пробел 1"],
            "reasoning": "Уверенный ответ.",
        },
    },
    {
        "question_id": "q1_f1",
        "question": "Уточнение первого вопроса",
        "answer": "Уточнённый ответ",
        "is_follow_up": True,
        "topic": "A",
        "follow_up_idx": 1,
        "evaluation": {
            "score": 2,
            "confidence": "low",
            "strengths": [],
            "gaps": ["Пробел 2"],
            "reasoning": "Ответ неполный.",
        },
    },
    {
        "question_id": "q2",
        "question": "Второй вопрос",
        "answer": "Второй ответ",
        "is_follow_up": False,
        "topic": "B",
        "follow_up_idx": 0,
        "evaluation": {
            "score": 5,
            "confidence": "high",
            "strengths": ["Сильная сторона 2"],
            "gaps": [],
            "reasoning": "Отличный ответ.",
        },
    },
]


def make_state() -> dict:
    return {
        "user_input": "Проведи мок-собеседование",
        "messages": [],
        "requirements": {
            "role": "Python-разработчик",
            "level": "middle",
            "skills": ["asyncio", "FastAPI"],
            "topics": ["A", "B"],
        },
        "interview_answers": ANSWERS,
        "interview_status": "completed",
        "final_report": {},
        "models": {"final_report": "fake-model"},
    }


def make_report_response() -> LlmResponse:
    response = FinalReport(
        strengths=["Сильные стороны от LLM"],
        weaknesses=["Слабые стороны от LLM"],
        recommendations=["Рекомендация от LLM"],
        overall_feedback="Итоговый отзыв от LLM.",
    ).model_dump()
    # Даже если модель вернёт лишние/неверные числа, код их игнорирует:
    # avg_score, total_answered и by_topic считаются по interview_answers.
    response.update(
        {
            "avg_score": 1.0,
            "total_answered": 1,
            "by_topic": {"Неверная тема": 1.0},
        }
    )
    return LlmResponse(
        response=response,
        elapsed_ms=30,
        input_tokens=300,
        output_tokens=100,
        price=0.01,
    )


class FinalReportTests(unittest.TestCase):
    def test_llm_schema_has_only_text_fields(self):
        """В response_format нет динамического dict вроде by_topic."""
        schema = FinalReport.model_json_schema()
        self.assertEqual(
            set(schema["properties"]),
            {
                "strengths",
                "weaknesses",
                "recommendations",
                "overall_feedback",
            },
        )
        self.assertEqual(set(schema["required"]), set(schema["properties"]))

    def test_recomputes_metrics_and_keeps_llm_text(self):
        state = make_state()
        with patch(
            "hr_mas.nodes.interview.llm_call",
            return_value=make_report_response(),
        ) as mock_llm:
            result = final_report(state)

        report = result["final_report"]
        self.assertEqual(report["avg_score"], 3.67)
        self.assertEqual(report["total_answered"], 3)
        self.assertEqual(report["by_topic"], {"A": 3.0, "B": 5.0})
        self.assertEqual(report["strengths"], ["Сильные стороны от LLM"])
        self.assertEqual(report["weaknesses"], ["Слабые стороны от LLM"])
        self.assertEqual(
            report["recommendations"], ["Рекомендация от LLM"]
        )
        self.assertEqual(report["overall_feedback"], "Итоговый отзыв от LLM.")
        self.assertEqual(result["input_tokens"], 300)
        self.assertEqual(result["output_tokens"], 100)
        self.assertEqual(result["price"], 0.01)
        self.assertEqual(result["llm_elapsed_time"], 30)
        self.assertEqual(result["interview_status"], "completed")
        self.assertIn("Средний балл: 3.67", result["messages"][-1]["content"])
        self.assertEqual(
            result["final_answer"], result["messages"][-1]["content"]
        )

        dialog = mock_llm.call_args.args[0]
        self.assertIn("Уточнение первого вопроса", dialog[1]["content"])
        self.assertIn("Номер follow-up: 1", dialog[1]["content"])
        self.assertEqual(
            mock_llm.call_args.kwargs["structure"], FinalReport
        )

    def test_user_exit_adds_partial_note(self):
        state = make_state()
        state["interview_status"] = "user_exit"
        with patch(
            "hr_mas.nodes.interview.llm_call",
            return_value=make_report_response(),
        ):
            result = final_report(state)

        self.assertIn(
            "Интервью завершено досрочно",
            result["final_report"]["overall_feedback"],
        )
        self.assertEqual(result["interview_status"], "user_exit")

    def test_no_answers_adds_note_and_zero_metrics(self):
        state = make_state()
        state["interview_answers"] = []
        with patch(
            "hr_mas.nodes.interview.llm_call",
            return_value=make_report_response(),
        ):
            result = final_report(state)

        report = result["final_report"]
        self.assertEqual(report["avg_score"], 0.0)
        self.assertEqual(report["total_answered"], 0)
        self.assertEqual(report["by_topic"], {})
        self.assertIn(
            "Ответов на вопросы не получено",
            report["overall_feedback"],
        )

    def test_llm_failure_falls_back_to_computed_metrics(self):
        state = make_state()
        with patch(
            "hr_mas.nodes.interview.llm_call",
            side_effect=RuntimeError("LLM недоступна"),
        ):
            result = final_report(state)

        report = result["final_report"]
        self.assertEqual(report["avg_score"], 3.67)
        self.assertEqual(report["total_answered"], 3)
        self.assertEqual(report["by_topic"], {"A": 3.0, "B": 5.0})
        self.assertIn("Не удалось получить текстовый отзыв", report["overall_feedback"])
        self.assertNotIn("input_tokens", result)


class SessionSaveTests(unittest.TestCase):
    def test_saves_report_to_sqlite_and_upserts_by_session_id(self):
        db_path = ROOT_DIR / "data" / f"test_sessions_{uuid.uuid4().hex}.db"
        try:
            state = make_state()
            state["final_report"] = {"avg_score": 4.0, "overall_feedback": "Хорошо"}
            state["session_id"] = "session-1"

            with patch(
                "hr_mas.nodes.interview.SESSIONS_DB_PATH", db_path
            ):
                result = session_save(state)

                updated = dict(state)
                updated["final_report"] = {"avg_score": 5.0}
                session_save(updated)

            self.assertEqual(result["session_id"], "session-1")
            connection = sqlite3.connect(db_path)
            try:
                rows = connection.execute(
                    """
                    SELECT session_id, saved_at, role, level,
                           interview_status, final_report
                    FROM interview_sessions
                    """
                ).fetchall()
            finally:
                connection.close()

            self.assertEqual(len(rows), 1)
            session_id, saved_at, role, level, status_doc, report_json = rows[0]
            self.assertEqual(session_id, "session-1")
            self.assertEqual(role, "Python-разработчик")
            self.assertEqual(level, "middle")
            self.assertEqual(status_doc, "completed")
            self.assertEqual(json.loads(report_json), {"avg_score": 5.0})
            datetime.fromisoformat(saved_at)
        finally:
            if db_path.exists():
                db_path.unlink()


if __name__ == "__main__":
    unittest.main()
