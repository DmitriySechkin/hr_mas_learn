"""Офлайн-тесты ноды questions_planner."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parents[1]
for _path in (ROOT_DIR / "src", ROOT_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from hr_mas.llm import LlmResponse  # noqa: E402
from hr_mas.nodes.interview import (  # noqa: E402
    DEFAULT_TOTAL_QUESTIONS,
    FALLBACK_QUESTIONS_NOTE,
    LLM_KNOWLEDGE_NOTE,
    questions_planner,
)
from hr_mas.schemas import QuestionsPlan  # noqa: E402


def make_llm_response(topics: list[dict]) -> LlmResponse:
    return LlmResponse(
        response={"topics": topics},
        elapsed_ms=15,
        input_tokens=120,
        output_tokens=40,
        price=0.002,
    )


def make_state(*, requirements=None, documents=None) -> dict:
    state = {
        "user_input": "Проведи мок-собеседование по Python middle",
        "messages": [],
        "models": {"questions_planner": "fake-model"},
    }
    if requirements is not None:
        state["requirements"] = requirements
    if documents is not None:
        state["question_documents"] = documents
    return state


def default_requirements() -> dict:
    return {
        "role": "Python-разработчик",
        "level": "middle",
        "total_questions": 7,
        "skills": ["asyncio", "FastAPI"],
        "topics": ["Python core", "Базы данных"],
    }


DEFAULT_TOPICS = [
    {
        "topic": "Python core",
        "questions": [
            "Что такое GIL?",
            "Чем list отличается от tuple?",
            "Как работает декоратор?",
            "Что такое генератор?",
        ],
    },
    {
        "topic": "Базы данных",
        "questions": [
            "Чем INNER JOIN отличается от LEFT JOIN?",
            "Что такое индекс?",
            "Как работает транзакция?",
        ],
    },
]


class QuestionsPlannerTests(unittest.TestCase):
    def test_uses_web_documents_and_passes_questions_by_topic(self):
        state = make_state(
            requirements=default_requirements(),
            documents=[
                {
                    "title": "Python interview",
                    "url": "https://example.com/python",
                    "content": "Материал про GIL, декораторы, asyncio и FastAPI.",
                }
            ],
        )

        with patch(
            "hr_mas.nodes.interview.llm_call",
            return_value=make_llm_response(DEFAULT_TOPICS),
        ) as mock_llm:
            result = questions_planner(state)

        self.assertEqual(
            result["questions_by_topic"],
            [
                {
                    "topic": "Python core",
                    "questions": [
                        {"text": "Что такое GIL?"},
                        {"text": "Чем list отличается от tuple?"},
                        {"text": "Как работает декоратор?"},
                        {"text": "Что такое генератор?"},
                    ],
                },
                {
                    "topic": "Базы данных",
                    "questions": [
                        {"text": "Чем INNER JOIN отличается от LEFT JOIN?"},
                        {"text": "Что такое индекс?"},
                        {"text": "Как работает транзакция?"},
                    ],
                },
            ],
        )
        self.assertEqual(len(result["ranked_questions"]), 7)
        self.assertEqual(
            result["ranked_questions"][0],
            {"text": "Что такое GIL?", "topic": "Python core"},
        )
        self.assertEqual(result["raw_questions"][-1], "Как работает транзакция?")
        self.assertEqual(
            result["interview_plan"],
            {
                "role": "Python-разработчик",
                "level": "middle",
                "topics": ["Python core", "Базы данных"],
                "questions": [
                    {
                        "question_id": "q1",
                        "text": "Что такое GIL?",
                        "topic": "Python core",
                    },
                    {
                        "question_id": "q2",
                        "text": "Чем list отличается от tuple?",
                        "topic": "Python core",
                    },
                    {
                        "question_id": "q3",
                        "text": "Как работает декоратор?",
                        "topic": "Python core",
                    },
                    {
                        "question_id": "q4",
                        "text": "Что такое генератор?",
                        "topic": "Python core",
                    },
                    {
                        "question_id": "q5",
                        "text": "Чем INNER JOIN отличается от LEFT JOIN?",
                        "topic": "Базы данных",
                    },
                    {
                        "question_id": "q6",
                        "text": "Что такое индекс?",
                        "topic": "Базы данных",
                    },
                    {
                        "question_id": "q7",
                        "text": "Как работает транзакция?",
                        "topic": "Базы данных",
                    },
                ],
                "total_questions": 7,
                "questions_source": "web",
                "freshness_note": "",
            },
        )
        self.assertEqual(result["messages"], [])
        self.assertEqual(result["input_tokens"], 120)
        self.assertEqual(result["output_tokens"], 40)
        self.assertEqual(result["price"], 0.002)
        self.assertEqual(result["llm_elapsed_time"], 15)

        mock_llm.assert_called_once()
        dialog = mock_llm.call_args.args[0]
        self.assertEqual(dialog[0]["role"], "system")
        self.assertIn("Нужно вопросов: 7", dialog[1]["content"])
        self.assertIn("Python interview", dialog[1]["content"])
        self.assertIn("Материал про GIL", dialog[1]["content"])
        self.assertEqual(
            mock_llm.call_args.kwargs["structure"], QuestionsPlan
        )

    def test_uses_requirements_when_documents_are_empty(self):
        state = make_state(requirements=default_requirements())
        state["question_documents"] = []

        with patch(
            "hr_mas.nodes.interview.llm_call",
            return_value=make_llm_response(DEFAULT_TOPICS),
        ) as mock_llm:
            result = questions_planner(state)

        self.assertEqual(
            result["interview_plan"]["questions_source"], "requirements"
        )
        self.assertEqual(result["interview_plan"]["freshness_note"], "")
        self.assertEqual(result["messages"], [])
        dialog = mock_llm.call_args.args[0]
        self.assertIn("Материалы веб-поиска отсутствуют", dialog[1]["content"])
        self.assertIn("Python-разработчик", dialog[1]["content"])

    def test_uses_llm_knowledge_and_adds_note_without_requirements(self):
        state = make_state()
        with patch(
            "hr_mas.nodes.interview.llm_call",
            return_value=make_llm_response(DEFAULT_TOPICS),
        ) as mock_llm:
            result = questions_planner(state)

        self.assertEqual(
            result["interview_plan"]["questions_source"], "llm_knowledge"
        )
        self.assertEqual(
            result["interview_plan"]["freshness_note"], LLM_KNOWLEDGE_NOTE
        )
        self.assertEqual(
            result["interview_plan"]["total_questions"],
            DEFAULT_TOTAL_QUESTIONS,
        )
        self.assertEqual(
            result["messages"],
            [{"role": "assistant", "content": LLM_KNOWLEDGE_NOTE}],
        )
        dialog = mock_llm.call_args.args[0]
        self.assertIn("Нужно вопросов: 7", dialog[1]["content"])
        self.assertIn("собственных знаний", dialog[1]["content"])

    def test_trims_questions_to_requested_total(self):
        requirements = default_requirements()
        requirements["total_questions"] = 4
        state = make_state(requirements=requirements)

        with patch(
            "hr_mas.nodes.interview.llm_call",
            return_value=make_llm_response(DEFAULT_TOPICS),
        ):
            result = questions_planner(state)

        self.assertEqual(len(result["ranked_questions"]), 4)
        self.assertEqual(
            result["interview_plan"]["total_questions"], 4
        )

    def test_llm_failure_returns_consistent_fallback_plan(self):
        state = make_state(requirements=default_requirements())

        with patch(
            "hr_mas.nodes.interview.llm_call",
            side_effect=RuntimeError("LLM недоступна"),
        ):
            result = questions_planner(state)

        plan = result["interview_plan"]
        self.assertEqual(plan["questions_source"], "fallback")
        self.assertEqual(plan["total_questions"], DEFAULT_TOTAL_QUESTIONS)
        self.assertEqual(len(plan["questions"]), DEFAULT_TOTAL_QUESTIONS)
        self.assertEqual(
            len(result["ranked_questions"]), DEFAULT_TOTAL_QUESTIONS
        )
        self.assertEqual(plan["freshness_note"], FALLBACK_QUESTIONS_NOTE)
        self.assertEqual(
            result["messages"][0]["content"], FALLBACK_QUESTIONS_NOTE
        )
        self.assertTrue(
            any("Python core" in item["text"] for item in result["ranked_questions"])
        )
        self.assertFalse(
            any("GIL" in item["text"] for item in result["ranked_questions"])
        )

    def test_empty_llm_plan_uses_fallback_and_keeps_metrics(self):
        state = make_state(requirements=default_requirements())

        with patch(
            "hr_mas.nodes.interview.llm_call",
            return_value=make_llm_response([]),
        ):
            result = questions_planner(state)

        self.assertEqual(
            result["interview_plan"]["questions_source"], "fallback"
        )
        self.assertEqual(
            result["interview_plan"]["total_questions"],
            DEFAULT_TOTAL_QUESTIONS,
        )
        self.assertEqual(result["input_tokens"], 120)
        self.assertEqual(result["output_tokens"], 40)
        self.assertEqual(result["price"], 0.002)
        self.assertEqual(result["llm_elapsed_time"], 15)
        self.assertEqual(
            result["messages"][0]["content"], FALLBACK_QUESTIONS_NOTE
        )

    def test_fallback_is_built_from_role_requirements(self):
        state = make_state(
            requirements={
                "role": "Бухгалтер",
                "level": "senior",
                "total_questions": 7,
                "skills": ["1С"],
                "topics": ["НДС"],
            }
        )

        with patch(
            "hr_mas.nodes.interview.llm_call",
            side_effect=RuntimeError("LLM недоступна"),
        ):
            result = questions_planner(state)

        texts = [item["text"] for item in result["ranked_questions"]]
        self.assertEqual(len(texts), 7)
        self.assertTrue(any("НДС" in text for text in texts))
        self.assertTrue(any("Бухгалтер" in text for text in texts))
        self.assertFalse(any("GIL" in text for text in texts))
        self.assertEqual(
            result["interview_plan"]["total_questions"], len(texts)
        )


if __name__ == "__main__":
    unittest.main()
