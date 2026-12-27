"""Сборка LangGraph-графа HR-агента."""

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from hr_mas.acl import last_review_message
from hr_mas.limits import (
    MAX_ANALITYC_ITERATIONS,
    MAX_REQUIREMENTS_ITERATIONS,
    MAX_REVIEW_ROUNDS,
)
from hr_mas.nodes.hitl import hitl_feedback
from hr_mas.nodes.interview import (
    COACH_ACTIONS,
    INTERVIEW_STATUS_COMPLETED,
    INTERVIEW_STATUS_USER_EXIT,
    answer_evaluator,
    coach,
    final_report,
    interviewer,
    interviewer_prepare,
    questions_loader,
    questions_planner,
    session_save,
    smalltalk,
)
from hr_mas.nodes.requirements import (
    requirements_agent,
    requirements_finalize,
    requirements_tools,
)
from hr_mas.nodes.reviewer import reviewer
from hr_mas.nodes.router import router
from hr_mas.nodes.vacancy_agent import vacancy_agent
from hr_mas.nodes.vacancy_tools import vacancy_tools
from hr_mas.runtime import AppRuntime
from hr_mas.schemas import RouterType
from hr_mas.state import AgentState


def should_continue(state: AgentState) -> str:
    """Куда идти после vacancy_agent: в тулы, на ревью или на финальный проход.

    Если лимит итераций исчерпан, а модель снова просит инструмент, тул НЕ
    выполняется и граф возвращается в ``vacancy_agent``: там срабатывает
    вынужденный финальный проход без инструментов, после которого ответ
    обязательно уходит ревьюеру.
    """
    messages = state.get("messages") or []
    if not messages:
        return "reviewer"
    last = messages[-1]
    if isinstance(last, dict):
        role = last.get("role")
        tool_calls = last.get("tool_calls")
    else:
        role = getattr(last, "type", None)
        tool_calls = getattr(last, "tool_calls", None)
    # add_messages хранит объекты LangChain (роль assistant — type="ai"),
    # а в юнит-тестах в состоянии могут быть dict-сообщения.
    if role in ("assistant", "ai") and tool_calls:
        if state.get("analityc_iterations", 0) < MAX_ANALITYC_ITERATIONS:
            return "tools"
        return "vacancy_agent"
    return "reviewer"


def should_review_continue(state: AgentState) -> str:
    """Куда идти после reviewer: на доработку ответа или завершить граф.

    Решение принимается по ``performative`` последнего сообщения в
    ``acl_history_review`` (а не по tool_calls):
    ``agree`` → END; ``refuse`` и раунд ревью не превышен → vacancy_agent;
    ``refuse`` и раунды исчерпаны → END (ответ принимается как есть, но
    ``completion_status`` в состоянии явно равен ``rejected``).
    """
    last = last_review_message(state.get("acl_history_review"))
    if last is None:
        return END

    performative = last.get("performative")
    if performative == "agree":
        return END
    if performative == "refuse":
        if int(state.get("review_round") or 0) < MAX_REVIEW_ROUNDS:
            return "vacancy_agent"
        return END
    return END


def route_by_intent(state: AgentState) -> str:
    """Выбрать ветку после router по интенту запроса.

    Уточнение сохраняем прежним: при ``need_clarification`` и
    доступном HITL идём в ``hitl_feedback``. Запросы на собеседование
    уходят в ReAct-агента сбора требований, smalltalk — в отдельную заглушку,
    остальное (аналитика вакансий и пока не реализованная помощь с резюме) —
    в прежнюю ветку ``vacancy_agent``.
    """
    hitl_number = state.get("hitl_number", -1)
    if hitl_number is None:
        hitl_number = -1

    if state.get("need_clarification") and hitl_number >= 0:
        return "hitl_feedback"

    query_type = state.get("query_type")
    if query_type == RouterType.interview or query_type == RouterType.interview.value:
        return "requirements_agent"
    if query_type == RouterType.hitl or query_type == RouterType.hitl.value:
        return "smalltalk"
    return "vacancy_agent"


def route_after_requirements_agent(state: AgentState) -> str:
    """После requirements_agent: в tools (если есть tool_calls) или в finalize."""
    messages = state.get("messages") or []
    if messages:
        last = messages[-1]
        if isinstance(last, dict):
            role = last.get("role")
            tool_calls = last.get("tool_calls")
        else:
            role = getattr(last, "type", None)
            tool_calls = getattr(last, "tool_calls", None)
        if role in ("assistant", "ai") and tool_calls:
            iterations = int(state.get("requirements_iterations") or 0)
            if iterations < MAX_REQUIREMENTS_ITERATIONS:
                return "tools"
            return "finalize"
    return "finalize"


def route_after_interviewer_prepare(state: AgentState) -> str:
    """Не задавать вопрос, если interviewer_prepare завершил интервью."""
    if state.get("interview_status") in (
        INTERVIEW_STATUS_COMPLETED,
        INTERVIEW_STATUS_USER_EXIT,
    ):
        return "complete"
    return "interviewer"


def route_after_interviewer(state: AgentState) -> str:
    """Пропустить оценщика, если интервью уже завершено интервьюером."""
    if state.get("interview_status") in (
        INTERVIEW_STATUS_COMPLETED,
        INTERVIEW_STATUS_USER_EXIT,
    ):
        return "complete"
    return "evaluate"


def route_after_coach(state: AgentState) -> str:
    """Выбрать действие ветки собеседования по решению коуча."""
    action = state.get("coach_action")
    return action if action in COACH_ACTIONS else "complete"


def build_graph(
    runtime: AppRuntime,
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    """Собрать и скомпилировать граф HR-агента.

    Ноды создаются как замыкания над переданным ``runtime``: модули нод не
    импортируют singleton и не зависят от глобального состояния.

    Args:
        runtime: запущенный ``AppRuntime`` (нужны ``openai_tools`` и ``mcp_client``).
        checkpointer: хранилище снимков состояний (например,
            ``AsyncSqliteSaver`` из ``hr_mas.checkpoint.open_checkpointer``).
            Если передан, при вызове графа нужно указать
            ``{"configurable": {"thread_id": ...}}``. Для HITL-пауз
            (``interrupt()`` в hitl/interview) checkpointer обязателен.

    Returns:
        Скомпилированный граф LangGraph.
    """

    def router_node(state: AgentState) -> dict:
        return router(state)

    def hitl_feedback_node(state: AgentState) -> dict:
        return hitl_feedback(state)

    def vacancy_agent_node(state: AgentState) -> dict:
        return vacancy_agent(state, runtime.openai_tools)

    async def vacancy_tools_node(state: AgentState) -> dict:
        return await vacancy_tools(state, runtime.mcp_client)

    def requirements_agent_node(state: AgentState) -> dict:
        return requirements_agent(state, runtime.openai_tools)

    async def requirements_tools_node(state: AgentState) -> dict:
        return await requirements_tools(state, runtime.mcp_client)

    async def questions_loader_node(state: AgentState) -> dict:
        return await questions_loader(state, runtime.mcp_client)

    def reviewer_node(state: AgentState) -> dict:
        return reviewer(state)

    builder = StateGraph(AgentState)
    builder.add_node("router", router_node)
    builder.add_node("hitl_feedback", hitl_feedback_node)
    builder.add_node("vacancy_agent", vacancy_agent_node)
    builder.add_node("vacancy_tools", vacancy_tools_node)
    builder.add_node("reviewer", reviewer_node)

    # Ветка проведения мок-собеседования.
    builder.add_node("smalltalk", smalltalk)
    builder.add_node("requirements_agent", requirements_agent_node)
    builder.add_node("requirements_tools", requirements_tools_node)
    builder.add_node("requirements_finalize", requirements_finalize)
    builder.add_node("questions_loader", questions_loader_node)
    builder.add_node("questions_planner", questions_planner)
    builder.add_node("interviewer_prepare", interviewer_prepare)
    builder.add_node("interviewer", interviewer)
    builder.add_node("answer_evaluator", answer_evaluator)
    builder.add_node("coach", coach)
    builder.add_node("final_report", final_report)
    builder.add_node("session_save", session_save)

    builder.add_edge(START, "router")
    builder.add_conditional_edges(
        "router",
        route_by_intent,
        {
            "hitl_feedback": "hitl_feedback",
            "requirements_agent": "requirements_agent",
            "vacancy_agent": "vacancy_agent",
            "smalltalk": "smalltalk",
        },
    )

    builder.add_edge("hitl_feedback", "router")
    builder.add_edge("smalltalk", END)

    builder.add_conditional_edges(
        "requirements_agent",
        route_after_requirements_agent,
        {
            "tools": "requirements_tools",
            "finalize": "requirements_finalize",
        },
    )
    builder.add_edge("requirements_tools", "requirements_agent")
    builder.add_edge("requirements_finalize", "questions_loader")

    builder.add_edge("questions_loader", "questions_planner")
    builder.add_edge("questions_planner", "interviewer_prepare")
    builder.add_conditional_edges(
        "interviewer_prepare",
        route_after_interviewer_prepare,
        {
            "interviewer": "interviewer",
            "complete": "final_report",
        },
    )
    builder.add_conditional_edges(
        "interviewer",
        route_after_interviewer,
        {
            "evaluate": "answer_evaluator",
            "complete": "final_report",
        },
    )
    builder.add_edge("answer_evaluator", "coach")
    builder.add_conditional_edges(
        "coach",
        route_after_coach,
        {
            "follow_up": "interviewer_prepare",
            "next": "interviewer_prepare",
            "pause": "session_save",
            "complete": "final_report",
        },
    )
    builder.add_edge("final_report", "session_save")
    builder.add_edge("session_save", END)
    builder.add_conditional_edges(
        "vacancy_agent",
        should_continue,
        {
            "tools": "vacancy_tools",
            "reviewer": "reviewer",
            "vacancy_agent": "vacancy_agent",
        },
    )
    builder.add_edge("vacancy_tools", "vacancy_agent")
    builder.add_conditional_edges(
        "reviewer",
        should_review_continue,
        {"vacancy_agent": "vacancy_agent", END: END},
    )

    return builder.compile(checkpointer=checkpointer)
