"""Взаимодействие с пользователем через ``interrupt()`` и ``Command``.

Ноды графа не читают stdin: они приостанавливают выполнение через
``interrupt(value)``. Вопрос попадает в чекпоинт, а ответ пользователь
передаёт при возобновлении через ``Command(resume=answer)``.
"""

import inspect
from collections.abc import Awaitable, Callable
from typing import Any

from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

INTERRUPT_TYPE_CLARIFICATION = "clarification"
INTERRUPT_TYPE_INTERVIEW_QUESTION = "interview_question"

# Совместимость с прежним поведением при запуске без доступного stdin.
DEFAULT_INTERRUPT_ANSWER = "Заглушка ответа"
MAX_INTERRUPTS = 100


def interrupt_question(payload: Any) -> str:
    """Достать текст вопроса из payload, переданного в ``interrupt()``."""
    if isinstance(payload, dict):
        for key in ("question", "prompt"):
            value = payload.get(key)
            if value:
                return str(value)
    return str(payload)


def read_interrupt_answer(payload: Any) -> str:
    """Прочитать ответ пользователя на вопрос из interrupt-payload."""
    question = interrupt_question(payload)
    try:
        # Вопрос показываем прямо в форме ввода, а не только в логе.
        return input(f"{question}\n> ")
    except (EOFError, OSError):
        return DEFAULT_INTERRUPT_ANSWER


async def run_interactive(
    graph: CompiledStateGraph,
    initial_input: Any,
    config: dict,
    ask: Callable[[Any], Any | Awaitable[Any]] | None = None,
    max_interrupts: int = MAX_INTERRUPTS,
) -> dict:
    """Выполнить граф, отвечая на interrupt-паузы через ``Command``.

    Если поток уже стоит на interrupt, начальный input не передаётся:
    граф продолжается с ожидающего вопроса. Это позволяет возобновить
    интервью после перезапуска ноутбука/процесса с тем же ``thread_id``.

    Args:
        graph: граф, скомпилированный с checkpointer.
        initial_input: начальное состояние или ``None``.
        config: конфигурация с ``configurable.thread_id``.
        ask: функция, которая получает payload interrupt и возвращает ответ
            (может быть async). По умолчанию спрашивает через ``input()``.
        max_interrupts: защита от бесконечного цикла пауз.

    Returns:
        Итоговое состояние графа.
    """
    ask = ask or read_interrupt_answer
    snapshot = await graph.aget_state(config)
    if snapshot.interrupts:
        # Не передаём initial_input повторно: иначе граф начнёт новый проход
        # с START вместо продолжения приостановленного интервью.
        result = snapshot.values
    else:
        result = await graph.ainvoke(initial_input, config)

    for _ in range(max_interrupts):
        snapshot = await graph.aget_state(config)
        if not snapshot.interrupts:
            return result

        payload = snapshot.interrupts[0].value
        answer = ask(payload)
        if inspect.isawaitable(answer):
            answer = await answer
        result = await graph.ainvoke(Command(resume=answer), config)

    raise RuntimeError(
        f"Граф не завершился за {max_interrupts} interrupt-пауз"
    )
