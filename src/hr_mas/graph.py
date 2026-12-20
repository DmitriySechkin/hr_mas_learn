"""Сборка LangGraph-графа HR-агента."""

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from hr_mas.nodes.hitl import hitl_feedback
from hr_mas.nodes.router import router
from hr_mas.nodes.vacancy_agent import vacancy_agent
from hr_mas.nodes.vacancy_tools import vacancy_tools
from hr_mas.runtime import AppRuntime
from hr_mas.state import AgentState

MAX_ANALITYC_ITERATIONS = 10


def should_continue(state: AgentState) -> str:
    """Куда идти после vacancy_agent: в тулы или в finalize."""
    last = state["messages"][-1]
    if last.get("role") == "assistant" and last.get("tool_calls"):
        if state.get("analityc_iterations", 0) < MAX_ANALITYC_ITERATIONS:
            return "tools"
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

    builder = StateGraph(AgentState)
    builder.add_node("router", router_node)
    builder.add_node("hitl_feedback", hitl_feedback_node)
    builder.add_node("vacancy_agent", vacancy_agent_node)
    builder.add_node("vacancy_tools", vacancy_tools_node)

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
        {"tools": "vacancy_tools", END: END},
    )
    builder.add_edge("vacancy_tools", "vacancy_agent")

    return builder.compile()
