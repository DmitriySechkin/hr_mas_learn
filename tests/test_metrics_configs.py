"""Офлайн-проверки консольного расчёта метрик.

Проверяют, что конфигурация идентифицируется всеми тремя моделями
(router / vacancy_agent / reviewer), дубль конфигурации устранён, а сводка
совпадает с опубликованной в README таблицей (если сохранённый прогон есть).
"""

import json
import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
for _path in (ROOT_DIR / "src", ROOT_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from hr_mas.metrics.runner import MODEL_CONFIGS, config_label  # noqa: E402
from scripts.run_metrics import EXPECTED_COLUMNS, build_frames  # noqa: E402

RUN_DIR = ROOT_DIR / "data" / "runs" / "2026-12-21_00-14-08"

# Строки из таблицы README «Выбранные конфигурации».
PUBLISHED_TABLE = {
    ("gpt-4o", "gpt-5.1", "gpt-5.1"): (0.90, 0.933, 30.2, 14696, 0.258),
    ("gpt-4o-mini", "gpt-5.1", "gpt-4o-mini"): (0.90, 0.90, 37.6, 16303, 0.243),
    ("gpt-4o", "gpt-4o", "gpt-5.1"): (0.80, 0.95, 31.8, 12442, 0.340),
    ("gpt-5.1", "gpt-4o", "gpt-4o"): (0.80, 0.95, 37.5, 12072, 0.332),
    ("gpt-4o-mini", "gpt-4o-mini", "gpt-4o-mini"): (0.70, 0.933, 30.6, 19616, 0.032),
    ("gpt-4o", "gpt-4o", "gpt-4o-mini"): (0.30, 0.55, 16.5, 4756, 0.119),
    ("gpt-4o", "gpt-4o-mini", "gpt-4o-mini"): (0.00, 0.20, None, None, 0.0),
}


def make_row(
    task_id: str,
    router: str,
    agent: str,
    reviewer: str,
    judge_score: int,
) -> dict:
    """Минимальная строка метрик для проверки группировки."""
    return {
        "task_id": task_id,
        "category": "salary",
        "query": "запрос",
        "models": {
            "router": router,
            "vacancy_agent": agent,
            "reviewer": reviewer,
        },
        "answer": "ответ",
        "expected_tools": ["search_vacancies"],
        "actual_tools": ["search_vacancies"],
        "input_tokens": 10,
        "output_tokens": 5,
        "price": 0.001,
        "llm_elapsed_time": 100,
        "agent_ms": 200,
        "tool_accuracy": 1.0,
        "judge_score": judge_score,
        "latency_ms": 200,
        "token_budget": 15,
        "throughput_tok_s": 50.0,
    }


class MetricsConfigTest(unittest.TestCase):
    """Сводка не склеивает разные модели оценщика."""

    def test_model_configs_are_unique_and_have_reviewer(self):
        self.assertEqual(len(MODEL_CONFIGS), 15)
        keys = [
            (cfg.get("router"), cfg.get("vacancy_agent"), cfg.get("reviewer"))
            for cfg in MODEL_CONFIGS
        ]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertTrue(all(cfg.get("reviewer") for cfg in MODEL_CONFIGS))
        self.assertEqual(
            config_label(MODEL_CONFIGS[0]),
            "R={} / A={} / Rev={}".format(
                MODEL_CONFIGS[0]["router"],
                MODEL_CONFIGS[0]["vacancy_agent"],
                MODEL_CONFIGS[0]["reviewer"],
            ),
        )

    def test_summary_and_export_include_reviewer(self):
        rows = [
            make_row("t1", "r", "a", "rev-1", 1),
            make_row("t2", "r", "a", "rev-1", 1),
            make_row("t3", "r", "a", "rev-2", 0),
            make_row("t4", "r", "a", "rev-2", 0),
        ]
        df, summary, by_category = build_frames(rows)

        self.assertIn("reviewer_model", EXPECTED_COLUMNS)
        self.assertIn("reviewer_model", df.columns)
        self.assertTrue(df["config_label"].str.contains("Rev=").all())
        self.assertEqual(len(summary), 2)
        self.assertEqual(
            set(summary["reviewer_model"]), {"rev-1", "rev-2"}
        )
        self.assertTrue(summary["config"].str.contains("Rev=").all())

        sr = dict(zip(summary["reviewer_model"], summary["SR"]))
        self.assertEqual(sr, {"rev-1": 1.0, "rev-2": 0.0})
        self.assertEqual(set(by_category.index.get_level_values(1)), {"salary"})
        self.assertTrue(
            all("Rev=" in label for label in by_category.index.get_level_values(0))
        )

    @unittest.skipUnless(RUN_DIR.exists(), "сохранённый прогон отсутствует")
    def test_reproduces_published_table(self):
        """build_frames на сохранённом прогоне даёт строки из таблицы README."""
        rows = json.loads(
            (RUN_DIR / "metrics_report.json").read_text(encoding="utf-8")
        )
        _, summary, _ = build_frames(rows)
        indexed = {
            (row["router_model"], row["agent_model"], row["reviewer_model"]): row
            for row in summary.to_dict("records")
        }

        for key, expected in PUBLISHED_TABLE.items():
            self.assertIn(key, indexed)
            row = indexed[key]
            sr, tool_accuracy, latency_s, token_budget, price = expected
            self.assertAlmostEqual(row["SR"], sr, places=2, msg=key)
            self.assertAlmostEqual(row["tool_accuracy"], tool_accuracy, places=3, msg=key)
            if latency_s is None:
                self.assertEqual(row["latency_ms"], 0, msg=key)
                self.assertEqual(row["token_budget"], 0, msg=key)
            else:
                self.assertAlmostEqual(
                    row["latency_ms"] / 1000, latency_s, places=1, msg=key
                )
                self.assertAlmostEqual(
                    row["token_budget"], token_budget, delta=1, msg=key
                )
            self.assertAlmostEqual(row["total_price_usd"], price, places=3, msg=key)


if __name__ == "__main__":
    unittest.main()
