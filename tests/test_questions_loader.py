"""Офлайн-тесты ноды questions_loader (поиск, отбор LLM, extract)."""

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parents[1]
for _path in (ROOT_DIR / "src", ROOT_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from hr_mas.llm import LlmResponse  # noqa: E402
from hr_mas.nodes.interview import (  # noqa: E402
    QUESTIONS_SEARCH_LIMIT,
    QUESTIONS_SELECT_LIMIT,
    questions_loader,
)
from hr_mas.schemas import QuestionSelection  # noqa: E402

SEARCH_RESULTS = [
    {
        "title": f"Результат {index}",
        "url": f"https://example.com/{index}",
        "content": f"Сниппет {index}",
        "score": 1.0 - index / 100,
    }
    for index in range(1, QUESTIONS_SEARCH_LIMIT + 1)
]

EXTRACT_RESULTS = {
    "total": QUESTIONS_SEARCH_LIMIT,
    "results": [
        {
            "title": f"Результат {index}",
            "url": f"https://example.com/{index}",
            "content": f"Детальный контент {index}",
        }
        for index in range(1, QUESTIONS_SEARCH_LIMIT + 1)
    ],
    "failed_results": [],
}


class FakeMCPClient:
    """MCP-клиент, возвращающий заранее заданные JSON-ответы."""

    def __init__(
        self,
        *,
        search_payload=None,
        extract_payload=None,
        search_error=None,
    ):
        self.search_payload = search_payload or {
            "query": "python interview",
            "total": len(SEARCH_RESULTS),
            "results": SEARCH_RESULTS,
        }
        self.extract_payload = extract_payload or EXTRACT_RESULTS
        self.search_error = search_error
        self.calls: list[tuple[str, dict]] = []

    async def call_mcp_tool(self, name, arguments):
        self.calls.append((name, arguments))
        if name == "web_search" and self.search_error is not None:
            raise self.search_error
        payload = (
            self.search_payload
            if name == "web_search"
            else self.extract_payload
        )
        return [SimpleNamespace(text=json.dumps(payload, ensure_ascii=False))]


def make_llm_response(indices: list[int]) -> LlmResponse:
    return LlmResponse(
        response={"selected_indices": indices},
        elapsed_ms=12,
        input_tokens=100,
        output_tokens=20,
        price=0.001,
    )


def make_state() -> dict:
    return {
        "user_input": "Проведи мок-собеседование по Python middle",
        "messages": [],
        "requirements": {
            "role": "Python-разработчик",
            "level": "middle",
            "skills": ["asyncio", "FastAPI"],
            "topics": ["GIL", "aiomysql"],
        },
        "models": {"questions_loader": "fake-model"},
    }


class QuestionsLoaderTests(unittest.IsolatedAsyncioTestCase):
    async def test_search_15_select_5_and_extract_content(self):
        state = make_state()
        mcp = FakeMCPClient()
        selected = [1, 3, 5, 7, 9]
        llm_result = make_llm_response(selected)

        with patch(
            "hr_mas.nodes.interview.llm_call",
            return_value=llm_result,
        ) as mock_llm:
            result = await questions_loader(state, mcp)

        self.assertEqual(
            mcp.calls[0],
            (
                "web_search",
                {
                    "query": "Python-разработчик middle interview questions",
                    "max_results": QUESTIONS_SEARCH_LIMIT,
                },
            ),
        )
        self.assertEqual(mcp.calls[1][0], "web_extract")
        self.assertEqual(
            mcp.calls[1][1],
            {
                "urls": [
                    f"https://example.com/{index}" for index in selected
                ]
            },
        )

        documents = result["question_documents"]
        self.assertEqual(len(documents), QUESTIONS_SELECT_LIMIT)
        self.assertEqual(
            documents[0],
            {
                "title": "Результат 1",
                "url": "https://example.com/1",
                "content": "Детальный контент 1",
            },
        )
        self.assertEqual(
            [doc["url"] for doc in documents],
            [f"https://example.com/{index}" for index in selected],
        )

        self.assertEqual(result["interview_status"], "active")
        self.assertEqual(result["input_tokens"], 100)
        self.assertEqual(result["output_tokens"], 20)
        self.assertEqual(result["price"], 0.001)
        self.assertEqual(result["llm_elapsed_time"], 12)

        mock_llm.assert_called_once()
        dialog = mock_llm.call_args.args[0]
        self.assertEqual(dialog[0]["role"], "system")
        self.assertIn("Python-разработчик", dialog[1]["content"])
        self.assertIn("middle", dialog[1]["content"])
        self.assertIn("asyncio", dialog[1]["content"])
        self.assertIn("GIL", dialog[1]["content"])
        self.assertEqual(
            mock_llm.call_args.kwargs["structure"], QuestionSelection
        )
        self.assertEqual(mock_llm.call_args.kwargs["model"], "fake-model")
        self.assertEqual(
            [name for name, _ in mcp.calls],
            ["web_search", "web_extract"],
        )

    async def test_fewer_llm_indices_are_padded_to_five(self):
        mcp = FakeMCPClient()
        with patch(
            "hr_mas.nodes.interview.llm_call",
            return_value=make_llm_response([2]),
        ):
            result = await questions_loader(make_state(), mcp)

        documents = result["question_documents"]
        self.assertEqual(len(documents), QUESTIONS_SELECT_LIMIT)
        self.assertEqual(documents[0]["url"], "https://example.com/2")
        self.assertEqual(
            {doc["url"] for doc in documents},
            {
                f"https://example.com/{index}"
                for index in range(1, QUESTIONS_SELECT_LIMIT + 1)
            },
        )

    async def test_search_failure_returns_empty_documents(self):
        mcp = FakeMCPClient(search_error=RuntimeError("Tavily недоступен"))
        with patch("hr_mas.nodes.interview.llm_call") as mock_llm:
            result = await questions_loader(make_state(), mcp)

        self.assertEqual(result["question_documents"], [])
        self.assertEqual(result["interview_status"], "active")
        mock_llm.assert_not_called()
        self.assertEqual([name for name, _ in mcp.calls], ["web_search"])

    async def test_extract_failure_returns_empty_documents_but_keeps_metrics(self):
        mcp = FakeMCPClient(
            extract_payload={"total": 0, "results": [], "failed_results": []}
        )
        with patch(
            "hr_mas.nodes.interview.llm_call",
            return_value=make_llm_response([1, 2, 3, 4, 5]),
        ):
            result = await questions_loader(make_state(), mcp)

        self.assertEqual(result["question_documents"], [])
        self.assertEqual(result["input_tokens"], 100)
        self.assertEqual(result["output_tokens"], 20)
        self.assertEqual(result["price"], 0.001)
        self.assertEqual(result["llm_elapsed_time"], 12)

    async def test_invalid_llm_indices_return_empty_without_extract(self):
        mcp = FakeMCPClient()
        with patch(
            "hr_mas.nodes.interview.llm_call",
            return_value=make_llm_response([0, 99]),
        ):
            result = await questions_loader(make_state(), mcp)

        self.assertEqual(result["question_documents"], [])
        self.assertEqual([name for name, _ in mcp.calls], ["web_search"])


if __name__ == "__main__":
    unittest.main()
