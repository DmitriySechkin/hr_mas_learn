"""Прогон тест-сета по конфигурациям моделей и сохранение отчётов.

Запуск из корня проекта::

    uv run python -m scripts.run_metrics                # все MODEL_CONFIGS
    uv run python -m scripts.run_metrics --configs 1    # одна конфигурация

Результаты: ``data/metrics_report.json``, ``data/metrics_experiments.csv``,
``data/metrics_summary.csv``, ``data/metrics_by_category.csv``.
"""

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
for _path in (ROOT_DIR / "src", ROOT_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

# Консоль Windows может не уметь печатать «→»/«❌» — не падаем на этом.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")

import pandas as pd  # noqa: E402

from hr_mas.checkpoint import open_checkpointer  # noqa: E402
from hr_mas.graph import build_graph  # noqa: E402
from hr_mas.logging_config import configure_logging  # noqa: E402
from hr_mas.metrics.runner import (  # noqa: E402
    MODEL_CONFIGS,
    bind_graph,
    config_label,
    run_all_configs_async,
)
from hr_mas.runtime import runtime  # noqa: E402

logger = logging.getLogger(__name__)

DATA_DIR = ROOT_DIR / "data"

EXPECTED_COLUMNS = [
    "config_label",
    "router_model",
    "agent_model",
    "reviewer_model",
    "task_id",
    "category",
    "query",
    "judge_score",
    "tool_accuracy",
    "actual_tools",
    "expected_tools",
    "latency_ms",
    "token_budget",
    "throughput_tok_s",
    "input_tokens",
    "output_tokens",
    "price",
    "completion_status",
    "final_answer_forced",
    "review_verdict",
    "review_round",
    "answer",
]


def build_frames(all_rows: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Собрать DataFrame экспериментов, сводку по конфигурациям и разбивку по категориям.

    Конфигурация идентифицируется тройкой ``router`` / ``vacancy_agent`` /
    ``reviewer``: без модели оценщика строки с разными ревьюерами склеивались.

    Args:
        all_rows: строки метрик из ``run_all_configs_async``.

    Returns:
        Кортеж ``(df, summary, by_category)``.
    """
    df = pd.DataFrame(all_rows)
    if "models" not in df.columns:
        df["models"] = [{} for _ in range(len(df))]
    df["router_model"] = df["models"].apply(
        lambda m: (m or {}).get("router") or "—"
    )
    df["agent_model"] = df["models"].apply(
        lambda m: (m or {}).get("vacancy_agent") or "—"
    )
    df["reviewer_model"] = df["models"].apply(
        lambda m: (m or {}).get("reviewer") or "—"
    )

    df["config_label"] = df.apply(
        lambda r: config_label(
            {
                "router": r["router_model"],
                "vacancy_agent": r["agent_model"],
                "reviewer": r["reviewer_model"],
            }
        ),
        axis=1,
    )

    defaults = {
        "completion_status": "",
        "final_answer_forced": False,
        "review_verdict": "",
        "review_round": 0,
    }
    for column, default in defaults.items():
        if column not in df.columns:
            df[column] = default

    df = df[EXPECTED_COLUMNS]

    # Группировка по всем трём моделям: иначе выбор оценщика теряется.
    summary = (
        df.groupby(["router_model", "agent_model", "reviewer_model"])
        .agg(
            n_tasks=("task_id", "count"),
            SR=("judge_score", "mean"),
            ER=("judge_score", lambda x: 1 - x.mean()),
            tool_accuracy=("tool_accuracy", "mean"),
            latency_ms=("latency_ms", "mean"),
            token_budget=("token_budget", "mean"),
            throughput_tok_s=("throughput_tok_s", "mean"),
            total_price_usd=("price", "sum"),
        )
        .round(3)
    )

    summary["config"] = summary.index.map(
        lambda t: config_label(
            {"router": t[0], "vacancy_agent": t[1], "reviewer": t[2]}
        )
    )
    summary = summary.reset_index()

    by_category = (
        df.groupby(["config_label", "category"])
        .agg(
            n=("task_id", "count"),
            SR=("judge_score", "mean"),
            tool_accuracy=("tool_accuracy", "mean"),
        )
        .round(3)
    )

    return df, summary, by_category


def save_reports(
    all_rows: list[dict],
    df: pd.DataFrame,
    summary: pd.DataFrame,
    by_category: pd.DataFrame | None = None,
) -> None:
    """Сохранить JSON-отчёт и CSV-таблицы в ``data/``.

    Args:
        all_rows: исходные строки метрик (для JSON).
        df: таблица экспериментов.
        summary: сводка по конфигурациям.
        by_category: разбивка по категориям (если передана).
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "metrics_report.json").write_text(
        json.dumps(all_rows, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    (DATA_DIR / "metrics_experiments.csv").write_text(
        df.to_csv(index=False), encoding="utf-8"
    )
    (DATA_DIR / "metrics_summary.csv").write_text(
        summary.to_csv(index=False), encoding="utf-8"
    )
    if by_category is not None:
        (DATA_DIR / "metrics_by_category.csv").write_text(
            by_category.reset_index().to_csv(index=False), encoding="utf-8"
        )


async def main(n_configs: int | None, concurrency: int, judge_model: str) -> None:
    """Прогнать метрики и сохранить отчёты.

    Args:
        n_configs: сколько первых конфигураций из ``MODEL_CONFIGS`` взять
            (``None`` — все).
        concurrency: ограничение параллельных конфигураций.
        judge_model: модель-судья.
    """
    configure_logging()
    configs = MODEL_CONFIGS[:n_configs] if n_configs else MODEL_CONFIGS

    await runtime.start()
    try:
        async with open_checkpointer() as checkpointer:
            graph = build_graph(runtime, checkpointer)
            bind_graph(graph)
            all_rows = await run_all_configs_async(
                configs, max_concurrency=concurrency, judge_model=judge_model
            )
    finally:
        await runtime.aclose()
        runtime.stop()

    df, summary, by_category = build_frames(all_rows)
    save_reports(all_rows, df, summary, by_category)

    logger.info("\n=== Сводка по конфигурациям ===")
    logger.info("%s", summary.to_string(index=False))
    logger.info("\n=== По категориям ===")
    logger.info("%s", by_category.to_string())
    logger.info("\nСохранено: %s", DATA_DIR / "metrics_report.json")
    logger.info("Сохранено: %s", DATA_DIR / "metrics_experiments.csv")
    logger.info("Сохранено: %s", DATA_DIR / "metrics_summary.csv")
    logger.info("Сохранено: %s", DATA_DIR / "metrics_by_category.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Прогон тест-сета по конфигурациям моделей.")
    parser.add_argument(
        "--configs",
        type=int,
        default=None,
        help="Сколько первых конфигураций взять (по умолчанию все).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="Максимум одновременных конфигураций (по умолчанию 4).",
    )
    parser.add_argument(
        "--judge-model",
        default="gpt-5.4-2026-03-05",
        help="Модель-судья (по умолчанию gpt-5.4-2026-03-05).",
    )
    args = parser.parse_args()
    asyncio.run(main(args.configs, args.concurrency, args.judge_model))
