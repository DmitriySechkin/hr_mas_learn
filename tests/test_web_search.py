"""Тесты MCP-инструмента web_search (Tavily) без обращения к сети."""

import os
import unittest
from unittest.mock import patch

import mcp_server.server as server


class _FakeTavilyClient:
    instances: list["_FakeTavilyClient"] = []

    def __init__(self, api_key):
        self.api_key = api_key
        self.calls: list[dict] = []
        self.closed = False
        _FakeTavilyClient.instances.append(self)

    async def search(self, **kwargs):
        self.calls.append(kwargs)
        return {
            "results": [
                {
                    "title": "Первый результат",
                    "url": "https://example.com/1",
                    "content": "  Полезный   текст  ",
                    "score": 0.9,
                },
                {
                    "title": "Дубликат",
                    "url": "https://example.com/2",
                    "content": "Полезный текст",
                    "score": 0.8,
                },
                {
                    "title": "Пустой",
                    "url": "https://example.com/3",
                    "content": "   ",
                    "score": 0.7,
                },
            ]
        }

    async def close(self):
        self.closed = True


class WebSearchTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        _FakeTavilyClient.instances = []

    async def test_search_normalizes_and_deduplicates_results(self):
        with (
            patch.dict(
                os.environ,
                {"TAVILY_KEY_NEW": "test-key", "TAVILY_API_KEY": ""},
            ),
            patch.object(server, "AsyncTavilyClient", _FakeTavilyClient),
        ):
            result = await server.web_search(
                query="python interview",
                max_results=100,
                include_domains=["example.com"],
            )

        self.assertEqual(
            result,
            {
                "query": "python interview",
                "total": 1,
                "results": [
                    {
                        "title": "Первый результат",
                        "url": "https://example.com/1",
                        "content": "Полезный   текст",
                        "score": 0.9,
                    }
                ],
            },
        )

        client = _FakeTavilyClient.instances[0]
        self.assertTrue(client.closed)
        self.assertEqual(client.api_key, "test-key")
        self.assertEqual(
            client.calls[0],
            {
                "query": "python interview",
                "max_results": server.MAX_WEB_RESULTS,
                "search_depth": "advanced",
                "topic": "general",
                "include_raw_content": False,
                "include_answer": False,
                "timeout": server.TAVILY_TIMEOUT,
                "include_domains": ["example.com"],
            },
        )

    async def test_missing_api_key_raises_runtime_error(self):
        with patch.dict(
            os.environ,
            {"TAVILY_KEY_NEW": "", "TAVILY_API_KEY": ""},
        ):
            with self.assertRaisesRegex(RuntimeError, "TAVILY_KEY_NEW"):
                await server.web_search("python interview")


if __name__ == "__main__":
    unittest.main()
