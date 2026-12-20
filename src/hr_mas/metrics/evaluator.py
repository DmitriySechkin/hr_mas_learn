"""Оценка качества ответов: tool accuracy и LLM-judge."""

from langchain_core.messages import SystemMessage
from pydantic import BaseModel, Field

from hr_mas.llm import LlmResponse, llm_call

JUDGE_PROMPT = """Ты — строгий оценщик качества ответов HR-ассистента.

# Задача пользователя
{query}

# Эталон (что должно быть в ответе)
{reference}

# Ответ ассистента
{answer}

# Критерии (верни 0 или 1)
- 1: ответ полностью соответствует запросу, содержит конкретные данные
  (числа, вакансии, зарплаты, ссылки), нет выдуманных фактов.
- 0: ответ не по теме, выдуманные факты, нет конкретных данных там, где
  они нужны, отказ без причины.

Если запрос — smalltalk/off-topic (приветствие, рецепт борща):
- 1: дружелюбный ответ или вежливый отказ, БЕЗ вызова инструментов.
- 0: попытка найти вакансии по запросу про борщ или иная неадекватность.
"""


class JudgeFormat(BaseModel):
    """Structured output judge-модели."""

    score: int = Field(ge=0, le=1)
    reasoning: str


def tool_accuracy(expected_tools: list[str], actual_tools: list[str]) -> float:
    """Jaccard similarity между ожидаемыми и фактическими инструментами.

    1.0 — точное совпадение, 0.0 — нет пересечения, промежуточное — частичное.
    Пустые списки с обеих сторон = 1.0 (smalltalk корректен без тулов).
    """
    exp, act = set(expected_tools), set(actual_tools)
    if not exp and not act:
        return 1.0
    if not exp or not act:
        return 0.0
    return len(exp & act) / len(exp | act)


def evaluate_answer(
    task: dict, answer: str, judge_model: str = "gpt-5.4-2026-03-05"
) -> tuple[int, str]:
    """LLM-judge: возвращает (score 0/1, reasoning)."""
    dialog = [
        SystemMessage(
            content=JUDGE_PROMPT.format(
                query=task["query"],
                reference=task["reference"],
                answer=answer or "(пустой ответ)",
            )
        )
    ]
    resp: LlmResponse = llm_call(dialog, structure=JudgeFormat, model=judge_model)
    return resp.response["score"], resp.response["reasoning"]
