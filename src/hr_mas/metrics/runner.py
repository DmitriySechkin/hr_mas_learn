"""Прогон тест-сета по конфигурациям моделей (параллельно, через asyncio)."""

import asyncio
import logging
import time
import uuid

from langgraph.graph.state import CompiledStateGraph

from hr_mas.metrics.evaluator import evaluate_answer, tool_accuracy
from hr_mas.metrics.test_set import TEST_SET

logger = logging.getLogger(__name__)

MODEL_CONFIGS: list[dict[str, str]] = [
    {"router": "gpt-4o-mini", "vacancy_agent": "gpt-4o-mini", "reviewer": "gpt-4o-mini"},
    {"router": "gpt-4o-mini", "vacancy_agent": "gpt-5.1", "reviewer": "gpt-4o-mini"},
    {"router": "gpt-4o-mini", "vacancy_agent": "gpt-4o-mini", "reviewer": "gpt-5.1"},
    {"router": "gpt-5.1", "vacancy_agent": "gpt-4o-mini", "reviewer": "gpt-5.1"},
    {"router": "gpt-5.1", "vacancy_agent": "gpt-5.1", "reviewer": "gpt-4o-mini"},
    {"router": "gpt-5.1", "vacancy_agent": "gpt-5.1", "reviewer": "gpt-5.1"},
    {"router": "gpt-4o", "vacancy_agent": "gpt-4o", "reviewer": "gpt-5.1"},
    {"router": "gpt-5.1", "vacancy_agent": "gpt-4o", "reviewer": "gpt-4o"},
    {"router": "gpt-4o", "vacancy_agent": "gpt-5.1", "reviewer": "gpt-4o"},
    {"router": "gpt-4o", "vacancy_agent": "gpt-5.1", "reviewer": "gpt-5.1"},
    {"router": "gpt-4o", "vacancy_agent": "gpt-4o-mini", "reviewer": "gpt-5.1"},
    {"router": "gpt-4o", "vacancy_agent": "gpt-5.1", "reviewer": "gpt-4o-mini"},
    {"router": "gpt-4o", "vacancy_agent": "gpt-4o", "reviewer": "gpt-4o-mini"},
    {"router": "gpt-4o", "vacancy_agent": "gpt-4o-mini", "reviewer": "gpt-4o-mini"},
    {"router": "gpt-4o", "vacancy_agent": "gpt-4o", "reviewer": "gpt-4o"},
]

_graph: CompiledStateGraph | None = None


def config_label(models: dict[str, str]) -> str:
    """Полная подпись конфигурации, включающая модель оценщика."""
    return (
        f"R={models.get('router', '—')} / "
        f"A={models.get('vacancy_agent', '—')} / "
        f"Rev={models.get('reviewer', '—')}"
    )


def bind_graph(graph: CompiledStateGraph) -> None:
    """Привязать граф к модулю метрик (вызывается один раз перед прогоном).

    Args:
        graph: скомпилированный граф из ``hr_mas.graph.build_graph``.
    """
    global _graph
    _graph = graph


def _get_graph() -> CompiledStateGraph:
    """Вернуть привязанный граф или упасть с понятной ошибкой."""
    if _graph is None:
        raise RuntimeError(
            "Граф не привязан: вызовите hr_mas.metrics.runner.bind_graph(graph) "
            "перед запуском метрик."
        )
    return _graph


async def run_task(task: dict, models: dict[str, str]) -> dict:
    """Прогнать одну задачу тест-сета через граф.

    Args:
        task: задача из ``TEST_SET`` (query, category, expected_tools, ...).
        models: модели конфигурации (``router`` / ``vacancy_agent`` /
            ``reviewer``).

    Returns:
        Строка метрик по задаче, включая статус ревью и признак
        вынужденного финального прохода.
    """
    graph = _get_graph()
    initial_state = {
        "user_input": task["query"],
        "messages": [],
        "need_clarification": False,
        "clarification_question": "",
        "query_type": None,
        "hitl_number": -1,
        "input_tokens": 0,
        "output_tokens": 0,
        "price": 0.0,
        "llm_elapsed_time": 0,
        "final_answer": "",
        "analityc_iterations": 0,
        "tool_trace": [],
        "models": models,
        "acl_history_review": [],
        "review_round": 0,
        "review_verdict": "",
        "force_final_answer": False,
        "final_answer_forced": False,
        "completion_status": "",
    }
    t0 = time.perf_counter()
    # У каждого прогона свой thread_id, иначе checkpointer подхватит
    # состояние предыдущей задачи с тем же идентификатором.
    config = {
        "configurable": {"thread_id": f"{task['id']}-{uuid.uuid4().hex}"}
    }
    final_state = await graph.ainvoke(initial_state, config)
    agent_ms = int((time.perf_counter() - t0) * 1000)

    return {
        "task_id": task["id"],
        "category": task["category"],
        "query": task["query"],
        "models": models,
        "answer": final_state["final_answer"],
        "expected_tools": task["expected_tools"],
        "actual_tools": final_state.get("tool_trace", []),
        "input_tokens": final_state["input_tokens"],
        "output_tokens": final_state["output_tokens"],
        "price": final_state["price"],
        "llm_elapsed_time": final_state["llm_elapsed_time"],
        "agent_ms": agent_ms,
        "completion_status": final_state.get("completion_status", ""),
        "final_answer_forced": final_state.get("final_answer_forced", False),
        "review_verdict": final_state.get("review_verdict", ""),
        "review_round": final_state.get("review_round", 0),
    }


async def run_experiment(
    models: dict[str, str], judge_model: str = "gpt-4o-mini"
) -> list[dict]:
    """Прогнать весь тест-сет на одной конфигурации моделей.

    Args:
        models: модели конфигурации (``router`` / ``vacancy_agent`` /
            ``reviewer``).
        judge_model: модель-судья для оценки ответов.

    Returns:
        Список строк метрик (по одной на задачу).
    """
    rows = []
    label = config_label(models)
    for i, task in enumerate(TEST_SET, 1):
        logger.info("[%s] %s/%s — %s...", label, i, len(TEST_SET), task["query"][:60])
        try:
            row = await run_task(task, models)
        except Exception as e:
            logger.error("Задача %s не выполнена: %s", task["id"], e)
            row = {
                "task_id": task["id"],
                "category": task["category"],
                "query": task["query"],
                "models": models,
                "answer": f"ERROR: {e}",
                "expected_tools": task["expected_tools"],
                "actual_tools": [],
                "input_tokens": 0,
                "output_tokens": 0,
                "price": 0.0,
                "llm_elapsed_time": 0,
                "agent_ms": 0,
                "completion_status": "error",
                "final_answer_forced": False,
                "review_verdict": "",
                "review_round": 0,
            }
        row["tool_accuracy"] = tool_accuracy(
            row["expected_tools"], row["actual_tools"]
        )
        try:
            score, reasoning = evaluate_answer(task, row["answer"], judge_model)
        except Exception as e:
            score, reasoning = 0, f"judge error: {e}"
        row["judge_score"] = score
        row["judge_reasoning"] = reasoning
        row["latency_ms"] = row["agent_ms"]
        row["token_budget"] = row["input_tokens"] + row["output_tokens"]
        row["throughput_tok_s"] = (
            round(row["output_tokens"] / row["llm_elapsed_time"] * 1000, 1)
            if row["llm_elapsed_time"] > 0
            else 0
        )
        rows.append(row)
    return rows


async def run_all_configs_async(
    configs: list[dict[str, str]],
    max_concurrency: int = 3,
    judge_model: str = "gpt-4o-mini",
) -> list[dict]:
    """Прогнать тест-сет по всем конфигурациям с ограничением параллелизма.

    MCP-сессия привязана к event loop, поэтому используются asyncio-задачи,
    а не ThreadPoolExecutor.

    Args:
        configs: список конфигураций моделей.
        max_concurrency: максимум одновременно идущих конфигураций.
        judge_model: модель-судья для оценки ответов.

    Returns:
        Плоский список строк метрик по всем конфигурациям. Повторы одинаковых
        троек ``router`` / ``vacancy_agent`` / ``reviewer`` пропускаются.
    """
    sem = asyncio.Semaphore(max_concurrency)
    # Страховка от случайного повтора конфигурации в переданном списке:
    # одна и та же тройка моделей не должна прогоняться дважды.
    unique_configs: list[dict[str, str]] = []
    seen: set[tuple] = set()
    for cfg in configs:
        key = (
            cfg.get("router"),
            cfg.get("vacancy_agent"),
            cfg.get("reviewer"),
        )
        if key in seen:
            logger.warning("Пропущен повтор конфигурации: %s", config_label(cfg))
            continue
        seen.add(key)
        unique_configs.append(cfg)

    async def bounded_run(cfg):
        async with sem:
            logger.info("\n════════ %s ════════", config_label(cfg))
            return await run_experiment(cfg, judge_model)

    results_per_config = await asyncio.gather(
        *[bounded_run(cfg) for cfg in unique_configs],
        return_exceptions=True,
    )

    all_rows = []
    for cfg, result in zip(unique_configs, results_per_config):
        if isinstance(result, Exception):
            logger.error("❌ %s: %s", cfg, result)
            continue
        all_rows.extend(result)
    logger.info("Тестовый прогон завершен!")
    return all_rows
