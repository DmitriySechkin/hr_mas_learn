"""Тесты MCP-инструментов web_search/web_extract (Tavily) без сети."""

import os
import unittest
from unittest.mock import patch

import mcp_server.server as server


class _FakeTavilyClient:
    instances: list["_FakeTavilyClient"] = []

    def __init__(self, api_key):
        self.api_key = api_key
        self.calls: list[dict] = []
        self.extract_calls: list[dict] = []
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

    async def extract(self, **kwargs):
        self.extract_calls.append(kwargs)
        return {
            "results": [
                {
                    "url": "https://example.com/1",
                    "title": "Страница 1",
                    "raw_content": "  Детальный контент страницы  ",
                },
                {
                    "url": "https://example.com/2",
                    "raw_content": "",
                },
            ],
            "failed_results": [
                {"url": "https://example.com/failed", "error": "timeout"}
            ],
        }

    async def close(self):
        self.closed = True


class WebSearchTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        _FakeTavilyClient.instances = []
        server._tavily_client = None
        server._tavily_client_key = None

    def tearDown(self):
        server._tavily_client = None
        server._tavily_client_key = None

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
        self.assertFalse(client.closed)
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

    async def test_client_is_reused_between_calls(self):
        with (
            patch.dict(
                os.environ,
                {"TAVILY_KEY_NEW": "test-key", "TAVILY_API_KEY": ""},
            ),
            patch.object(server, "AsyncTavilyClient", _FakeTavilyClient),
        ):
            await server.web_search("first query")
            await server.web_search("second query")

        self.assertEqual(len(_FakeTavilyClient.instances), 1)
        client = _FakeTavilyClient.instances[0]
        self.assertEqual(
            [call["query"] for call in client.calls],
            ["first query", "second query"],
        )
        self.assertFalse(client.closed)

    async def test_client_is_recreated_when_api_key_changes(self):
        with patch.object(server, "AsyncTavilyClient", _FakeTavilyClient):
            with patch.dict(
                os.environ,
                {"TAVILY_KEY_NEW": "first-key", "TAVILY_API_KEY": ""},
            ):
                await server.web_search("first query")
            with patch.dict(
                os.environ,
                {"TAVILY_KEY_NEW": "second-key", "TAVILY_API_KEY": ""},
            ):
                await server.web_search("second query")

        self.assertEqual(len(_FakeTavilyClient.instances), 2)
        first, second = _FakeTavilyClient.instances
        self.assertTrue(first.closed)
        self.assertEqual(first.api_key, "first-key")
        self.assertFalse(second.closed)
        self.assertEqual(second.api_key, "second-key")

    async def test_extract_returns_urls_and_detailed_content(self):
        with (
            patch.dict(
                os.environ,
                {"TAVILY_KEY_NEW": "test-key", "TAVILY_API_KEY": ""},
            ),
            patch.object(server, "AsyncTavilyClient", _FakeTavilyClient),
        ):
            result = await server.web_extract(
                urls=["https://example.com/1", "https://example.com/2"],
                extract_depth="advanced",
            )

        self.assertEqual(
            result,
            {
                "total": 1,
                "results": [
                    {
                        "url": "https://example.com/1",
                        "title": "Страница 1",
                        "content": "Детальный контент страницы",
                    }
                ],
                "failed_results": [
                    {"url": "https://example.com/failed", "error": "timeout"}
                ],
            },
        )

        client = _FakeTavilyClient.instances[0]
        self.assertEqual(
            client.extract_calls[0],
            {
                "urls": ["https://example.com/1", "https://example.com/2"],
                "extract_depth": "advanced",
                "format": "markdown",
                "timeout": server.TAVILY_TIMEOUT,
            },
        )
        self.assertFalse(client.closed)

    async def test_missing_api_key_raises_runtime_error(self):
        with patch.dict(
            os.environ,
            {"TAVILY_KEY_NEW": "", "TAVILY_API_KEY": ""},
        ):
            with self.assertRaisesRegex(RuntimeError, "TAVILY_KEY_NEW"):
                await server.web_search("python interview")


if __name__ == "__main__":
    unittest.main()
