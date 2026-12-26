"""Сборка LangGraph-графа HR-агента."""

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from hr_mas.acl import last_review_message
from hr_mas.limits import MAX_ANALITYC_ITERATIONS, MAX_REVIEW_ROUNDS
from hr_mas.nodes.hitl import hitl_feedback
from hr_mas.nodes.reviewer import reviewer
from hr_mas.nodes.router import router
from hr_mas.nodes.vacancy_agent import vacancy_agent
from hr_mas.nodes.vacancy_tools import vacancy_tools
from hr_mas.runtime import AppRuntime
from hr_mas.state import AgentState


def should_continue(state: AgentState) -> str:
    """Куда идти после vacancy_agent: в тулы, на ревью или на финальный проход.

    Если лимит итераций исчерпан, а модель снова просит инструмент, тул НЕ
    выполняется и граф возвращается в ``vacancy_agent``: там срабатывает
    вынужденный финальный проход без инструментов, после которого ответ
    обязательно уходит ревьюеру.
    """
    last = state["messages"][-1]
    if last.get("role") == "assistant" and last.get("tool_calls"):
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


def build_graph(runtime: AppRuntime) -> CompiledStateGraph:
    """Собрать и скомпилировать граф HR-агента.

    Ноды создаются как замыкания над переданным ``runtime``: модули нод не
    импортируют singleton и не зависят от глобального состояния.

    Args:
        runtime: запущенный ``AppRuntime`` (нужны ``openai_tools`` и ``mcp_client``).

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

    def reviewer_node(state: AgentState) -> dict:
        return reviewer(state)

    builder = StateGraph(AgentState)
    builder.add_node("router", router_node)
    builder.add_node("hitl_feedback", hitl_feedback_node)
    builder.add_node("vacancy_agent", vacancy_agent_node)
    builder.add_node("vacancy_tools", vacancy_tools_node)
    builder.add_node("reviewer", reviewer_node)

    builder.add_edge(START, "router")
    builder.add_conditional_edges(
        "router",
        lambda s: (
            "hitl_feedback"
            if s["need_clarification"] and s["hitl_number"] >= 0
            else "vacancy_agent"
        ),
        {
            "hitl_feedback": "hitl_feedback",
            "vacancy_agent": "vacancy_agent",
        },
    )

    builder.add_edge("hitl_feedback", "router")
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

    return builder.compile()
