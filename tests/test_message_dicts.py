"""Проверки, что диалоги с LLM собираются из dict-сообщений OpenAI."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parents[1]
for _path in (ROOT_DIR / "src", ROOT_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from langgraph.graph.message import add_messages  # noqa: E402

from hr_mas.config import (  # noqa: E402
    LLM_CONNECT_TIMEOUT_SEC,
    LLM_TIMEOUT_SEC,
)
from hr_mas.llm import llm_call  # noqa: E402
from hr_mas.nodes.hitl import hitl_feedback  # noqa: E402
from hr_mas.nodes.interview import interviewer  # noqa: E402
from hr_mas.state import AgentState  # noqa: E402


class LlmCallMessageFormatTest(unittest.TestCase):
    """llm_call передаёт провайдеру только dict-сообщения."""

    def _call(self, payload):
        captured: dict = {}

        class FakeCompletions:
            def create(self, **kwargs):
                captured.update(kwargs)
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(content="ответ")
                        )
                    ],
                    usage=SimpleNamespace(
                        prompt_tokens=3, completion_tokens=2
                    ),
                )

        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=FakeCompletions())
        )
        with patch("hr_mas.llm.OpenAI", return_value=fake_client):
            result = llm_call(payload, model="fake-model")
        return result, captured

    def test_string_prompt_is_wrapped_in_dict_messages(self):
        result, captured = self._call("Привет")

        self.assertEqual(
            captured["messages"],
            [
                {"role": "system", "content": "Ты полезный помощник"},
                {"role": "user", "content": "Привет"},
            ],
        )
        self.assertTrue(
            all(isinstance(message, dict) for message in captured["messages"])
        )
        self.assertEqual(result.response, "ответ")

    def test_prepared_dict_dialog_is_passed_as_is(self):
        dialog = [
            {"role": "system", "content": "Ты помощник"},
            {"role": "user", "content": "Привет"},
            {"role": "assistant", "content": "Здравствуйте"},
        ]

        _, captured = self._call(dialog)

        self.assertEqual(captured["messages"], dialog)

    def test_openai_client_uses_configured_timeouts(self):
        class FakeCompletions:
            def create(self, **kwargs):
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(content="ответ")
                        )
                    ],
                    usage=SimpleNamespace(
                        prompt_tokens=3, completion_tokens=2
                    ),
                )

        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=FakeCompletions())
        )
        with patch("hr_mas.llm.OpenAI", return_value=fake_client) as openai_cls:
            llm_call("Привет", model="fake-model")

        timeout = openai_cls.call_args.kwargs["timeout"]
        self.assertEqual(timeout.read, LLM_TIMEOUT_SEC)
        self.assertEqual(timeout.connect, LLM_CONNECT_TIMEOUT_SEC)


class NodeMessageFormatTest(unittest.TestCase):
    """HITL и ветка интервью добавляют dict-сообщения с ролями OpenAI."""

    @patch("hr_mas.nodes.hitl.interrupt", return_value="Москва")
    @patch("builtins.input")
    def test_hitl_adds_assistant_and_user_dict_messages(
        self, mock_input, mock_interrupt
    ):
        state = {
            "messages": [{"role": "user", "content": "Исходный запрос"}],
            "clarification_question": "Какой город?",
            "hitl_number": 2,
        }

        result = hitl_feedback(state)

        # Вопрос уходит в interrupt-payload, а ввод выполняется вызывающим
        # кодом, а не внутри ноды графа.
        mock_interrupt.assert_called_once_with(
            {"type": "clarification", "question": "Какой город?"}
        )
        mock_input.assert_not_called()

        # Нода возвращает только новые сообщения: add_messages дописывает их
        # к уже накопленной истории в состоянии.
        self.assertEqual(
            result["messages"],
            [
                {"role": "assistant", "content": "Какой город?"},
                {"role": "user", "content": "Москва"},
            ],
        )
        merged = add_messages(state["messages"], result["messages"])
        self.assertEqual(
            [message.type for message in merged],
            ["human", "ai", "human"],
        )

    @patch("hr_mas.nodes.interview.interrupt", return_value="Python-разработчик")
    def test_interviewer_uses_user_role_instead_of_human(self, _interrupt):
        result = interviewer(
            {
                "user_input": "",
                "messages": [],
                "last_question": "Что такое GIL?",
                "last_question_id": "q1",
                "last_question_topic": "python",
                "last_is_follow_up": False,
                "current_question_idx": 0,
            }
        )

        self.assertEqual(
            result["messages"],
            [
                {"role": "assistant", "content": "Что такое GIL?"},
                {"role": "user", "content": "Python-разработчик"},
            ],
        )


class StateMessagesReducerTest(unittest.TestCase):
    """messages в состоянии накапливаются через add_messages."""

    def test_messages_annotated_with_add_messages(self):
        annotation = AgentState.__annotations__["messages"]
        self.assertIn(add_messages, annotation.__metadata__)


if __name__ == "__main__":
    unittest.main()
