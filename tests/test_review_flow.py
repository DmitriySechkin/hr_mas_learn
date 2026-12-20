"""Офлайн-проверки FIPA-ACL-ревью (protocol=review) без сети и LLM.

Запуск из корня проекта::

    .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""

import asyncio
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import get_type_hints
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parents[1]
for _path in (ROOT_DIR / "src", ROOT_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from langchain_core.messages import (  # noqa: E402
    AIMessage,
    HumanMessage,
    SystemMessage,
)
from langgraph.graph import END  # noqa: E402

from hr_mas.acl import (  # noqa: E402
    REVIEWER_NAME,
    USER_NAME,
    VACANCY_AGENT_NAME,
    FipaACLProtoMsg,
    build_acl_message,
    to_agent_messages,
)
from hr_mas.graph import (  # noqa: E402
    MAX_ANALITYC_ITERATIONS,
    MAX_REVIEW_ROUNDS,
    build_graph,
    should_continue,
    should_review_continue,
)
from hr_mas.llm import LlmResponse  # noqa: E402
from hr_mas.nodes import reviewer as reviewer_module  # noqa: E402
from hr_mas.prompts import vacancy_agent_prompt  # noqa: E402

USER_INPUT = "Какие зарплаты Python-разработчиков в Москве?"
MESSAGE_KEYS = {"sender", "receiver", "performative", "language", "ontology", "content"}


class FakeMessage:
    """Минимальное assistant-сообщение OpenAI для vacancy_agent."""

    def __init__(self, content=None, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls or []


class FakeRuntime:
    """Runtime-заглушка: графу нужны только openai_tools и mcp_client."""

    openai_tools: list = []
    mcp_client = None


def llm_response(response):
    """Собрать LlmResponse с фиксированными метриками."""
    return LlmResponse(
        response=response,
        elapsed_ms=1,
        input_tokens=10,
        output_tokens=5,
        price=0.0001,
    )


def make_state() -> dict:
    """Начальное состояние графа (как в scripts/run_demo.py)."""
    return {
        "user_input": USER_INPUT,
        "messages": [],
        "need_clarification": False,
        "clarification_question": "",
        "query_type": None,
        "hitl_number": -1,
        "input_tokens": 0,
        "output_tokens": 0,
        "price": 0.0,
        "llm_elapsed_time": 0,
        "analityc_answer": "",
        "analityc_iterations": 0,
        "tool_trace": [],
        "models": {
            "router": "fake-router",
            "vacancy_agent": "fake-agent",
            "reviewer": "fake-reviewer",
        },
        "acl_history_review": [],
        "review_round": 0,
        "review_verdict": "",
    }


def _content(message) -> str:
    """Текст сообщения: dict из графа или langchain-объект."""
    if isinstance(message, dict):
        return message.get("content") or ""
    return getattr(message, "content", "") or ""


def _role(message) -> str | None:
    """Роль сообщения: dict из графа или langchain-объект."""
    if isinstance(message, dict):
        return message.get("role")
    return getattr(message, "type", None)


def approve() -> dict:
    """Ответ LLM-ревьюера: одобрено."""
    return {"verdict": "approve", "issues": [], "suggestions": []}


def revise(issue: str = "не раскрыт регион") -> dict:
    """Ответ LLM-ревьюера: нужна доработка."""
    return {
        "verdict": "revise",
        "issues": [issue],
        "suggestions": ["добавь разбивку по городам"],
    }


class ReviewFlowTest(unittest.TestCase):
    """Сценарии полного прохода графа с подменёнными LLM-вызовами."""

    def _run(self, answers: list[str], verdicts: list[dict]):
        """Прогнать граф; вернуть final state и журналы вызовов."""
        agent_dialogs: list[list] = []
        reviewer_dialogs: list[list] = []
        calls = {"agent": 0, "reviewer": 0}

        def fake_router(dialog, **kwargs):
            return llm_response(
                {
                    "query_type": "analys",
                    "need_clarification": False,
                    "clarification_question": "",
                }
            )

        def fake_agent(dialog, **kwargs):
            agent_dialogs.append(list(dialog))
            index = min(calls["agent"], len(answers) - 1)
            calls["agent"] += 1
            return llm_response(FakeMessage(content=answers[index]))

        def fake_reviewer(dialog, **kwargs):
            reviewer_dialogs.append(list(dialog))
            index = min(calls["reviewer"], len(verdicts) - 1)
            calls["reviewer"] += 1
            return llm_response(verdicts[index])

        graph = build_graph(FakeRuntime())
        with (
            patch("hr_mas.nodes.router.llm_call", fake_router),
            patch("hr_mas.nodes.vacancy_agent.llm_call", fake_agent),
            patch("hr_mas.nodes.reviewer.llm_call", fake_reviewer),
        ):
            final = asyncio.run(graph.ainvoke(make_state()))

        return final, agent_dialogs, reviewer_dialogs, calls

    def test_request_refuse_request_agree(self):
        """Trace: inform(user) → request → refuse → revised request → agree."""
        final, _, _, calls = self._run(
            ["Ответ 1", "Ответ 2"], [revise(), approve()]
        )

        history = final["acl_history_review"]
        self.assertEqual(
            [message["performative"] for message in history],
            ["inform", "request", "refuse", "request", "agree"],
        )

        # Все сообщения — FipaACLProtoMsg с ровно теми полями протокола.
        for message in history:
            self.assertEqual(set(message), MESSAGE_KEYS)
            self.assertEqual(message["language"], "ru")
            self.assertEqual(message["ontology"], "vacancies")
            self.assertIsInstance(message["content"], str)

        # Первое сообщение — запрос пользователя.
        user_message = history[0]
        self.assertEqual(user_message["sender"], USER_NAME)
        self.assertEqual(user_message["receiver"], VACANCY_AGENT_NAME)
        self.assertEqual(user_message["content"], USER_INPUT)

        _, request, refuse, revised_request, agree = history
        self.assertEqual(
            (request["sender"], request["receiver"]),
            (VACANCY_AGENT_NAME, REVIEWER_NAME),
        )
        self.assertEqual(
            (refuse["sender"], refuse["receiver"]),
            (REVIEWER_NAME, VACANCY_AGENT_NAME),
        )
        self.assertEqual(request["content"], "Ответ 1")
        self.assertEqual(revised_request["content"], "Ответ 2")

        # refuse — человекочитаемый текст замечаний и предложений, не JSON.
        self.assertIn("Нужна доработка", refuse["content"])
        self.assertIn("не раскрыт регион", refuse["content"])
        self.assertIn("добавь разбивку по городам", refuse["content"])
        self.assertNotIn('{"verdict"', refuse["content"])

        # agree — человекочитаемое одобрение.
        self.assertIn("одобрен", agree["content"])
        self.assertNotIn('{"verdict"', agree["content"])

        self.assertEqual(calls["agent"], 2)
        self.assertEqual(calls["reviewer"], 2)
        self.assertEqual(final["review_round"], 2)
        self.assertEqual(final["review_verdict"], "approve")

    def test_max_review_rounds_accepts_answer_as_is(self):
        """При постоянном refuse граф делает 1 ревизию и завершается."""
        final, _, _, calls = self._run(
            ["Ответ 1", "Ответ 2"], [revise("мало данных"), revise("мало данных")]
        )

        history = final["acl_history_review"]
        self.assertEqual(
            [message["performative"] for message in history],
            ["inform", "request", "refuse", "request", "refuse"],
        )
        self.assertEqual(MAX_REVIEW_ROUNDS, 2)
        self.assertEqual(final["review_round"], MAX_REVIEW_ROUNDS)
        self.assertEqual(final["review_verdict"], "revise")
        # 1 исходный ответ + 1 попытка ревизии.
        self.assertEqual(calls["agent"], 2)
        self.assertEqual(calls["reviewer"], 2)

    def test_reviewer_gets_whole_history_as_messages(self):
        """Ревьюер видит всю историю: user — HumanMessage, агенты — AIMessage."""
        _, _, reviewer_dialogs, _ = self._run(
            ["Ответ 1", "Ответ 2"], [revise(), approve()]
        )

        self.assertEqual(len(reviewer_dialogs), 2)

        first = reviewer_dialogs[0]
        self.assertIsInstance(first[0], SystemMessage)
        self.assertEqual(len(first), 3)  # system + user + vacancy_agent
        self.assertEqual(_content(first[1]), f"{USER_NAME}: {USER_INPUT}")
        self.assertEqual(_content(first[2]), f"{VACANCY_AGENT_NAME}: Ответ 1")

        self.assertIsInstance(first[1], HumanMessage)
        self.assertIsInstance(first[2], AIMessage)

        second = reviewer_dialogs[1]
        contents = [_content(message) for message in second]
        self.assertEqual(len(second), 5)  # system + user + request + refuse + request
        self.assertEqual(contents[1], f"{USER_NAME}: {USER_INPUT}")
        self.assertEqual(contents[2], f"{VACANCY_AGENT_NAME}: Ответ 1")
        self.assertTrue(contents[3].startswith(f"{REVIEWER_NAME}: "))
        self.assertIn("не раскрыт регион", contents[3])
        self.assertEqual(contents[4], f"{VACANCY_AGENT_NAME}: Ответ 2")

    def test_agent_gets_history_after_messages_without_user(self):
        """Аналитик: system, messages, затем история ревью без user-сообщения."""
        _, agent_dialogs, _, _ = self._run(
            ["Ответ 1", "Ответ 2"], [revise(), approve()]
        )

        self.assertEqual(len(agent_dialogs), 2)

        first = agent_dialogs[0]
        self.assertEqual(_content(first[0]), vacancy_agent_prompt)
        self.assertEqual(_content(first[1]), USER_INPUT)
        self.assertEqual(len(first), 2)  # истории ревью ещё нет

        second = agent_dialogs[1]
        contents = [_content(message) for message in second]
        # system с инструкцией на ревизию + messages (human + assistant) + история ревью
        self.assertIn("Ревью ответа", contents[0])
        self.assertEqual(contents[1], USER_INPUT)
        self.assertEqual(contents[2], "Ответ 1")
        self.assertEqual(contents[3], f"{VACANCY_AGENT_NAME}: Ответ 1")
        self.assertTrue(contents[4].startswith(f"{REVIEWER_NAME}: "))
        self.assertIn("не раскрыт регион", contents[4])
        # user-сообщение не дублируется в истории — оно уже в messages.
        self.assertFalse(any(text.startswith(f"{USER_NAME}: ") for text in contents))
        for message in second[3:]:
            self.assertIsInstance(message, AIMessage)

    def test_user_message_seeded_once(self):
        """Пользовательское сообщение кладётся в историю один раз."""
        tool_call = SimpleNamespace(
            id="call_1",
            function=SimpleNamespace(name="search_vacancies", arguments="{}"),
        )
        answers = [
            FakeMessage(content="", tool_calls=[tool_call]),
            FakeMessage(content="Ответ после тула"),
        ]
        calls = {"agent": 0}

        def fake_router(dialog, **kwargs):
            return llm_response(
                {
                    "query_type": "analys",
                    "need_clarification": False,
                    "clarification_question": "",
                }
            )

        def fake_agent(dialog, **kwargs):
            index = min(calls["agent"], len(answers) - 1)
            calls["agent"] += 1
            return llm_response(answers[index])

        graph = build_graph(FakeRuntime())
        with (
            patch("hr_mas.nodes.router.llm_call", fake_router),
            patch("hr_mas.nodes.vacancy_agent.llm_call", fake_agent),
            patch(
                "hr_mas.nodes.reviewer.llm_call",
                lambda *a, **k: llm_response(approve()),
            ),
        ):
            final = asyncio.run(graph.ainvoke(make_state()))

        history = final["acl_history_review"]
        self.assertEqual(
            [message["performative"] for message in history],
            ["inform", "request", "agree"],
        )
        self.assertEqual(
            [message["sender"] for message in history],
            [USER_NAME, VACANCY_AGENT_NAME, REVIEWER_NAME],
        )
        self.assertEqual(history[0]["content"], USER_INPUT)
        self.assertEqual(final["tool_trace"], ["search_vacancies"])

    def test_messages_and_acl_history_untouched(self):
        """messages не переиспользуются под ревью, основной acl_history не создаётся."""
        final, _, _, _ = self._run(["Ответ 1", "Ответ 2"], [revise(), approve()])

        self.assertNotIn("acl_history", final)
        self.assertEqual(len(final["messages"]), 3)
        self.assertEqual(
            [_role(message) for message in final["messages"]],
            ["human", "assistant", "assistant"],
        )
        self.assertEqual(_content(final["messages"][1]), "Ответ 1")
        self.assertEqual(_content(final["messages"][2]), "Ответ 2")


class ReviewIsLlmOnlyTest(unittest.TestCase):
    """Ревьюер не использует регулярные выражения — решает только LLM."""

    def test_no_regex_helpers_in_reviewer(self):
        self.assertNotIn("re", vars(reviewer_module))
        self.assertFalse(hasattr(reviewer_module, "find_technical_leaks"))


class ReviewRoutingTest(unittest.TestCase):
    """Юнит-проверки роутинга: performative, а не tool_calls."""

    def test_should_continue_goes_to_reviewer(self):
        state = make_state()
        state["messages"] = [{"role": "assistant", "content": "ответ"}]
        self.assertEqual(should_continue(state), "reviewer")

    def test_should_continue_keeps_tools_branch(self):
        state = make_state()
        state["messages"] = [
            {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]}
        ]
        self.assertEqual(should_continue(state), "tools")

    def test_should_continue_stops_after_iteration_limit(self):
        state = make_state()
        state["analityc_iterations"] = MAX_ANALITYC_ITERATIONS
        state["messages"] = [
            {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]}
        ]
        self.assertEqual(should_continue(state), END)

    def _review_state(self, performative: str, review_round: int) -> dict:
        state = make_state()
        state["acl_history_review"] = [
            build_acl_message(USER_NAME, VACANCY_AGENT_NAME, "inform", USER_INPUT),
            build_acl_message(
                REVIEWER_NAME,
                VACANCY_AGENT_NAME,
                performative,
                "Ответ одобрен."
                if performative == "agree"
                else "Нужна доработка ответа.\nЗамечания:\n- x",
            ),
        ]
        state["review_round"] = review_round
        return state

    def test_should_review_continue_agree(self):
        self.assertEqual(should_review_continue(self._review_state("agree", 1)), END)

    def test_should_review_continue_refuse_within_limit(self):
        state = self._review_state("refuse", 1)
        self.assertEqual(should_review_continue(state), "vacancy_agent")
        state["review_round"] = MAX_REVIEW_ROUNDS - 1
        self.assertEqual(should_review_continue(state), "vacancy_agent")

    def test_should_review_continue_refuse_limit_reached(self):
        state = self._review_state("refuse", MAX_REVIEW_ROUNDS)
        self.assertEqual(should_review_continue(state), END)

    def test_should_review_continue_ignores_tool_calls(self):
        state = self._review_state("agree", 1)
        state["messages"] = [
            {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]}
        ]
        self.assertEqual(should_review_continue(state), END)

    def test_should_review_continue_without_history(self):
        self.assertEqual(should_review_continue(make_state()), END)


class AclHelpersTest(unittest.TestCase):
    """Формат сообщений, AIMessage-контекст и разбор вердикта."""

    def test_fipa_acl_proto_msg_fields(self):
        self.assertEqual(set(get_type_hints(FipaACLProtoMsg)), MESSAGE_KEYS)

    def test_build_acl_message(self):
        message = build_acl_message(
            VACANCY_AGENT_NAME, REVIEWER_NAME, "request", "текст"
        )
        self.assertEqual(
            message,
            {
                "sender": VACANCY_AGENT_NAME,
                "receiver": REVIEWER_NAME,
                "performative": "request",
                "language": "ru",
                "ontology": "vacancies",
                "content": "текст",
            },
        )
        self.assertEqual(
            build_acl_message(USER_NAME, VACANCY_AGENT_NAME, "inform", "вопрос")[
                "performative"
            ],
            "inform",
        )
        with self.assertRaises(ValueError):
            build_acl_message(USER_NAME, VACANCY_AGENT_NAME, "notify", "x")

    def test_to_agent_messages(self):
        history = [
            build_acl_message(USER_NAME, VACANCY_AGENT_NAME, "inform", "вопрос"),
            build_acl_message(VACANCY_AGENT_NAME, REVIEWER_NAME, "request", "ответ"),
            build_acl_message(
                REVIEWER_NAME,
                VACANCY_AGENT_NAME,
                "refuse",
                "Нужна доработка ответа.\nЗамечания:\n- мало данных",
            ),
        ]

        full = to_agent_messages(history)
        self.assertEqual(
            [message.content for message in full],
            [
                f"{USER_NAME}: вопрос",
                f"{VACANCY_AGENT_NAME}: ответ",
                f"{REVIEWER_NAME}: Нужна доработка ответа.\nЗамечания:\n- мало данных",
            ],
        )
        self.assertIsInstance(full[0], HumanMessage)
        self.assertTrue(
            all(isinstance(message, AIMessage) for message in full[1:])
        )
        self.assertEqual(
            [message.name for message in full],
            [USER_NAME, VACANCY_AGENT_NAME, REVIEWER_NAME],
        )

        without_user = to_agent_messages(history, include_user=False)
        self.assertEqual(len(without_user), 2)
        self.assertEqual(without_user[0].content, f"{VACANCY_AGENT_NAME}: ответ")

        self.assertEqual(to_agent_messages([]), [])


if __name__ == "__main__":
    unittest.main()
