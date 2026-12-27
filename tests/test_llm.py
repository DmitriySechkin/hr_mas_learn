"""Проверки совместимости llm_call с OpenAI-совместимыми провайдерами."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parents[1]
for _path in (ROOT_DIR / "src", ROOT_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from pydantic import BaseModel  # noqa: E402

from hr_mas.llm import llm_call  # noqa: E402


class Answer(BaseModel):
    value: str


class FakeCompletions:
    """Фейковый chat.completions: запоминает имя метода и kwargs."""

    def __init__(self):
        self.calls: list[tuple[str, dict]] = []

    def _usage(self):
        return SimpleNamespace(prompt_tokens=3, completion_tokens=2)

    def create(self, **kwargs):
        self.calls.append(("create", kwargs))
        return SimpleNamespace(
            choices=[
                SimpleNamespace(message=SimpleNamespace(content="ответ"))
            ],
            usage=self._usage(),
        )

    def parse(self, **kwargs):
        self.calls.append(("parse", kwargs))
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        parsed=Answer(value="ok"),
                        content='{"value": "ok"}',
                    )
                )
            ],
            usage=self._usage(),
        )


class LlmCallProviderCompatibilityTest(unittest.TestCase):
    """llm_call не отправляет пустой tools и не зависит от beta-неймспейса."""

    def _call(self, **kwargs):
        completions = FakeCompletions()
        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=completions)
        )
        with patch("hr_mas.llm.OpenAI", return_value=fake_client):
            result = llm_call("Привет", model="GigaChat/GigaChat-3-Pro", **kwargs)
        return result, completions.calls

    def test_structured_call_does_not_send_empty_tools(self):
        result, calls = self._call(structure=Answer)

        method, call_kwargs = calls[0]
        self.assertEqual(method, "parse")
        self.assertNotIn("tools", call_kwargs)
        self.assertEqual(call_kwargs["response_format"], Answer)
        self.assertEqual(result.response, {"value": "ok"})

    def test_text_call_does_not_send_empty_tools(self):
        result, calls = self._call()

        method, call_kwargs = calls[0]
        self.assertEqual(method, "create")
        self.assertNotIn("tools", call_kwargs)
        self.assertEqual(result.response, "ответ")

    def test_none_and_empty_tools_are_omitted(self):
        for tools in (None, []):
            with self.subTest(tools=tools):
                _, calls = self._call(tools=tools)

                self.assertNotIn("tools", calls[0][1])

    def test_non_empty_tools_are_passed(self):
        tools = [{"type": "function", "function": {"name": "demo"}}]

        _, calls = self._call(tools=tools)

        self.assertEqual(calls[0][1]["tools"], tools)

    def test_structured_call_uses_chat_completions_parse(self):
        # FakeCompletions не имеет beta-неймспейса: обращение к
        # client.beta.chat.completions.parse упало бы с AttributeError.
        _, calls = self._call(structure=Answer)

        self.assertEqual(calls[0][0], "parse")


if __name__ == "__main__":
    unittest.main()
