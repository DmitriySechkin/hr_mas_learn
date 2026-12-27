"""Офлайн-тесты interviewer, answer_evaluator и coach."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parents[1]
for _path in (ROOT_DIR / "src", ROOT_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from hr_mas.graph import route_after_interviewer  # noqa: E402
from hr_mas.llm import LlmResponse  # noqa: E402
from hr_mas.nodes.interview import (  # noqa: E402
    answer_evaluator,
    coach,
    interviewer,
    smalltalk,
)
from hr_mas.schemas import AnswerEvaluation  # noqa: E402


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
        "interview_plan": {
            "role": "Python-разработчик",
            "level": "middle",
            "topics": ["A", "B"],
            "questions": [
                {
                    "question_id": "q1",
                    "text": "Первый вопрос",
                    "topic": "A",
                },
                {
                    "question_id": "q2",
                    "text": "Второй вопрос",
                    "topic": "A",
                },
                {
                    "question_id": "q3",
                    "text": "Третий вопрос",
                    "topic": "B",
                },
            ],
            "total_questions": 3,
        },
        "current_question_idx": 0,
        "current_follow_up_idx": 0,
        "last_question": "",
        "last_question_id": "",
        "last_question_topic": "",
        "last_is_follow_up": False,
        "last_answer": "",
        "last_evaluation": {},
        "interview_answers": [],
        "interview_status": "active",
        "models": {
            "answer_evaluator": "fake-model",
        },
    }


def make_evaluation(**overrides) -> LlmResponse:
    data = {
        "score": 3,
        "confidence": "medium",
        "is_dont_know": False,
        "is_off_topic": False,
        "needs_follow_up": True,
        "needs_hint": False,
        "follow_up_question": "Уточните, пожалуйста, ответ.",
        "strengths": ["Ответ по теме"],
        "gaps": ["Не хватает деталей"],
        "reasoning": "Ответ частичный.",
    }
    data.update(overrides)
    return LlmResponse(
        response=AnswerEvaluation(**data).model_dump(),
        elapsed_ms=20,
        input_tokens=50,
        output_tokens=10,
        price=0.003,
    )


class InterviewerTests(unittest.TestCase):
    def test_asks_main_question_and_saves_answer(self):
        state = make_state()
        with (
            patch(
                "hr_mas.nodes.interview._read_input",
                return_value="Мой ответ",
            ),
            patch("builtins.print"),
        ):
            result = interviewer(state)

        self.assertEqual(result["interview_status"], "active")
        self.assertEqual(result["last_question"], "Первый вопрос")
        self.assertEqual(result["last_question_id"], "q1")
        self.assertEqual(result["last_question_topic"], "A")
        self.assertEqual(result["last_answer"], "Мой ответ")
        self.assertFalse(result["last_is_follow_up"])
        self.assertEqual(
            result["messages"],
            [
                {"role": "assistant", "content": "Первый вопрос"},
                {"role": "user", "content": "Мой ответ"},
            ],
        )
        self.assertNotIn("coach_action", result)

    def test_question_is_passed_to_input_prompt(self):
        state = make_state()
        with (
            patch(
                "builtins.input",
                return_value="Мой ответ",
            ) as mock_input,
            patch("builtins.print"),
        ):
            result = interviewer(state)

        self.assertEqual(
            mock_input.call_args.args[0],
            "Первый вопрос\n> ",
        )
        self.assertEqual(result["last_answer"], "Мой ответ")

    def test_asks_follow_up_question_from_last_evaluation(self):
        state = make_state()
        state["current_follow_up_idx"] = 1
        state["last_evaluation"] = {
            "follow_up_question": "Что именно происходит с GIL?"
        }
        with (
            patch(
                "hr_mas.nodes.interview._read_input",
                return_value="Уточнённый ответ",
            ),
            patch("builtins.print"),
        ):
            result = interviewer(state)

        self.assertEqual(
            result["last_question"],
            "Что именно происходит с GIL?",
        )
        self.assertEqual(result["last_question_id"], "q1_f1")
        self.assertEqual(result["last_question_topic"], "A")
        self.assertTrue(result["last_is_follow_up"])
        self.assertEqual(result["last_answer"], "Уточнённый ответ")

    def test_exit_keyword_sets_user_exit(self):
        state = make_state()
        with (
            patch(
                "hr_mas.nodes.interview._read_input",
                return_value="Выход!",
            ),
            patch("builtins.print"),
        ):
            result = interviewer(state)

        self.assertEqual(result["interview_status"], "user_exit")
        self.assertEqual(result["coach_action"], "complete")
        self.assertEqual(result["last_answer"], "Выход!")
        self.assertEqual(result["last_question_id"], "q1")

    def test_no_questions_left_sets_completed_without_input(self):
        state = make_state()
        state["current_question_idx"] = 3
        with patch(
            "hr_mas.nodes.interview._read_input"
        ) as mock_input:
            result = interviewer(state)

        self.assertEqual(result["interview_status"], "completed")
        self.assertEqual(result["coach_action"], "complete")
        self.assertEqual(result["messages"], [])
        mock_input.assert_not_called()


class AnswerEvaluatorTests(unittest.TestCase):
    def test_saves_evaluation_and_appends_answer_record(self):
        state = make_state()
        state.update(
            {
                "last_question": "Первый вопрос",
                "last_question_id": "q1",
                "last_question_topic": "A",
                "last_is_follow_up": False,
                "last_answer": "Мой ответ",
            }
        )
        with patch(
            "hr_mas.nodes.interview.llm_call",
            return_value=make_evaluation(),
        ) as mock_llm:
            result = answer_evaluator(state)

        evaluation = result["last_evaluation"]
        self.assertEqual(evaluation["score"], 3)
        self.assertTrue(evaluation["needs_follow_up"])
        self.assertEqual(
            evaluation["follow_up_question"],
            "Уточните, пожалуйста, ответ.",
        )
        self.assertEqual(len(result["interview_answers"]), 1)
        self.assertEqual(
            result["interview_answers"][0],
            {
                "question_id": "q1",
                "question": "Первый вопрос",
                "answer": "Мой ответ",
                "is_follow_up": False,
                "topic": "A",
                "follow_up_idx": 0,
                "evaluation": evaluation,
            },
        )
        self.assertEqual(result["input_tokens"], 50)
        self.assertEqual(result["output_tokens"], 10)
        self.assertEqual(result["price"], 0.003)
        self.assertEqual(result["llm_elapsed_time"], 20)

        mock_llm.assert_called_once()
        dialog = mock_llm.call_args.args[0]
        self.assertIn("Первый вопрос", dialog[1]["content"])
        self.assertIn("Мой ответ", dialog[1]["content"])
        self.assertIn("asyncio", dialog[1]["content"])
        self.assertEqual(
            mock_llm.call_args.kwargs["structure"], AnswerEvaluation
        )

    def test_dont_know_forces_low_confidence_and_no_follow_up(self):
        state = make_state()
        state["last_answer"] = "Не знаю."
        with patch(
            "hr_mas.nodes.interview.llm_call",
            return_value=make_evaluation(
                is_dont_know=True,
                confidence="high",
                needs_follow_up=True,
            ),
        ):
            result = answer_evaluator(state)

        evaluation = result["last_evaluation"]
        self.assertTrue(evaluation["is_dont_know"])
        self.assertEqual(evaluation["confidence"], "low")
        self.assertFalse(evaluation["needs_follow_up"])
        self.assertEqual(evaluation["follow_up_question"], "")

    def test_explicit_dont_know_is_detected_from_answer(self):
        state = make_state()
        state["last_answer"] = "не знаю"
        with patch(
            "hr_mas.nodes.interview.llm_call",
            return_value=make_evaluation(
                is_dont_know=False,
                confidence="high",
                needs_follow_up=True,
            ),
        ):
            result = answer_evaluator(state)

        self.assertTrue(result["last_evaluation"]["is_dont_know"])
        self.assertFalse(result["last_evaluation"]["needs_follow_up"])

    def test_full_confident_answer_disables_follow_up(self):
        state = make_state()
        state["last_answer"] = "Полный ответ"
        with patch(
            "hr_mas.nodes.interview.llm_call",
            return_value=make_evaluation(
                score=4,
                confidence="high",
                needs_follow_up=True,
            ),
        ):
            result = answer_evaluator(state)

        self.assertFalse(result["last_evaluation"]["needs_follow_up"])
        self.assertEqual(
            result["last_evaluation"]["follow_up_question"], ""
        )

    def test_second_follow_up_disables_follow_up(self):
        state = make_state()
        state["current_follow_up_idx"] = 2
        state["last_answer"] = "Ответ"
        with patch(
            "hr_mas.nodes.interview.llm_call",
            return_value=make_evaluation(
                needs_follow_up=True,
                confidence="medium",
            ),
        ):
            result = answer_evaluator(state)

        self.assertFalse(result["last_evaluation"]["needs_follow_up"])
        self.assertEqual(
            result["last_evaluation"]["follow_up_question"], ""
        )


class SmalltalkTests(unittest.TestCase):
    def test_returns_static_hr_message(self):
        with patch("builtins.print"):
            result = smalltalk({"messages": []})

        self.assertEqual(result["interview_status"], "active")
        self.assertEqual(len(result["messages"]), 1)
        self.assertEqual(result["messages"][0]["role"], "assistant")
        self.assertIn("HR-ассистент", result["messages"][0]["content"])
        self.assertEqual(
            result["final_answer"], result["messages"][0]["content"]
        )


class CoachTests(unittest.TestCase):
    def test_follow_up_stays_on_same_question(self):
        state = make_state()
        state["last_evaluation"] = {"needs_follow_up": True}

        result = coach(state)

        self.assertEqual(result["coach_action"], "follow_up")
        self.assertEqual(result["current_question_idx"], 0)
        self.assertEqual(result["current_follow_up_idx"], 1)
        self.assertEqual(result["interview_status"], "active")

    def test_follow_up_limit_moves_to_next_question(self):
        state = make_state()
        state["current_follow_up_idx"] = 2
        state["last_evaluation"] = {"needs_follow_up": True}

        result = coach(state)

        self.assertEqual(result["coach_action"], "next")
        self.assertEqual(result["current_question_idx"], 1)
        self.assertEqual(result["current_follow_up_idx"], 0)

    def test_dont_know_moves_to_next_question(self):
        state = make_state()
        state["last_evaluation"] = {
            "is_dont_know": True,
            "confidence": "low",
        }

        result = coach(state)

        self.assertEqual(result["coach_action"], "next")
        self.assertEqual(result["current_question_idx"], 1)
        self.assertEqual(result["current_follow_up_idx"], 0)

    def test_dont_know_on_last_question_completes(self):
        state = make_state()
        state["current_question_idx"] = 2
        state["last_evaluation"] = {
            "is_dont_know": True,
            "confidence": "low",
        }

        result = coach(state)

        self.assertEqual(result["coach_action"], "complete")
        self.assertEqual(result["current_question_idx"], 3)
        self.assertEqual(result["current_follow_up_idx"], 0)
        self.assertEqual(result["interview_status"], "completed")

    def test_next_completes_after_last_question(self):
        state = make_state()
        state["current_question_idx"] = 2
        state["last_evaluation"] = {}

        result = coach(state)

        self.assertEqual(result["coach_action"], "complete")
        self.assertEqual(result["current_question_idx"], 3)
        self.assertEqual(result["interview_status"], "completed")

    def test_normal_answer_moves_to_next_question(self):
        state = make_state()
        state["last_evaluation"] = {
            "needs_follow_up": False,
            "is_dont_know": False,
        }

        result = coach(state)

        self.assertEqual(result["coach_action"], "next")
        self.assertEqual(result["current_question_idx"], 1)
        self.assertEqual(result["current_follow_up_idx"], 0)

    def test_user_exit_keeps_indices_and_routes_complete(self):
        state = make_state()
        state["interview_status"] = "user_exit"
        state["current_question_idx"] = 1
        state["current_follow_up_idx"] = 2
        state["last_evaluation"] = {"needs_follow_up": True}

        result = coach(state)

        self.assertEqual(result["coach_action"], "complete")
        self.assertEqual(result["interview_status"], "user_exit")
        # Индексы не меняются: coach не возвращает их в обновлении.
        self.assertNotIn("current_question_idx", result)
        self.assertNotIn("current_follow_up_idx", result)

    def test_route_after_interviewer(self):
        self.assertEqual(
            route_after_interviewer({"interview_status": "active"}),
            "evaluate",
        )
        self.assertEqual(
            route_after_interviewer({"interview_status": "user_exit"}),
            "complete",
        )
        self.assertEqual(
            route_after_interviewer({"interview_status": "completed"}),
            "complete",
        )


if __name__ == "__main__":
    unittest.main()
