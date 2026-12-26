"""Исходные данные инструментов для проверки ответа ревьюером.

Ревьюер проверяет не только полноту и отсутствие технических деталей, но и
достоверность чисел. Для этого вместе с историей диалога он получает
компактную выжимку из ``messages``: выборки поиска (id вакансий, количество
наблюдений) и расчёты агрегаторов (медиана, min/max, число наблюдений).
"""

import json
from typing import Any

MAX_DETAILED_VACANCIES = 100
MAX_RAW_RESULT_CHARS = 4000


def _message_role(message: Any) -> str | None:
    """Роль сообщения из ``messages`` (dict графа или langchain-объект)."""
    if isinstance(message, dict):
        return message.get("role")
    return getattr(message, "type", None)


def _message_content(message: Any) -> Any:
    """Содержимое сообщения из ``messages``."""
    if isinstance(message, dict):
        return message.get("content")
    return getattr(message, "content", None)


def _tool_calls(message: Any) -> list:
    """Tool calls ассистента (dict графа или langchain-объект)."""
    if isinstance(message, dict):
        calls = message.get("tool_calls")
    else:
        calls = getattr(message, "tool_calls", None)
    if isinstance(calls, list):
        return calls
    return list(calls or [])


def _tool_call_info(call: Any) -> tuple[str | None, Any, str | None]:
    """Достать id, имя и аргументы tool call в разных форматах."""
    if isinstance(call, dict):
        function = call.get("function") or {}
        call_id = call.get("id")
        name = function.get("name") or call.get("name")
        arguments = (
            function.get("arguments")
            if "arguments" in function
            else call.get("args")
        )
        return call_id, name, arguments

    function = getattr(call, "function", None)
    call_id = getattr(call, "id", None)
    if function is not None:
        return (
            call_id,
            getattr(function, "name", None),
            getattr(function, "arguments", None),
        )
    return call_id, getattr(call, "name", None), getattr(call, "args", None)


def _decode_arguments(arguments: Any) -> Any:
    """Разобрать JSON-аргументы tool call, если это строка."""
    if not isinstance(arguments, str):
        return arguments
    try:
        return json.loads(arguments)
    except json.JSONDecodeError:
        return arguments


def _decode_content(content: Any) -> Any:
    """Разобрать JSON-ответ инструмента; не-JSON оставить строкой."""
    if not isinstance(content, str):
        return content
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return content


def collect_tool_evidence(messages: list[Any] | None) -> list[dict]:
    """Собрать вызовы инструментов и их результаты из ``messages``.

    Args:
        messages: история состояния графа (assistant с ``tool_calls`` и
            сообщения ``role="tool"``).

    Returns:
        Список словарей ``{"tool", "arguments", "result"}`` в порядке вызовов.
    """
    pending: dict[str, tuple[str | None, Any]] = {}
    evidence: list[dict] = []

    for message in messages or []:
        role = _message_role(message)
        if role == "assistant":
            for call in _tool_calls(message):
                call_id, name, arguments = _tool_call_info(call)
                if call_id:
                    pending[call_id] = (name, _decode_arguments(arguments))
        elif role == "tool":
            if isinstance(message, dict):
                call_id = message.get("tool_call_id")
            else:
                call_id = getattr(message, "tool_call_id", None)
            name, arguments = pending.pop(
                call_id, (None, None)
            ) if call_id else (None, None)
            evidence.append(
                {
                    "tool": name or "unknown_tool",
                    "arguments": arguments,
                    "result": _decode_content(_message_content(message)),
                }
            )
    return evidence


def _salary_text(salary: Any) -> str:
    """Краткое представление зарплаты вакансии."""
    if not isinstance(salary, dict):
        return "—"
    salary_from = salary.get("from")
    salary_to = salary.get("to")
    currency = salary.get("currency") or ""
    if salary.get("agreement") and not (salary_from or salary_to):
        return "по договорённости"
    if salary_from and salary_to:
        return f"{salary_from}–{salary_to} {currency}".strip()
    if salary_from:
        return f"от {salary_from} {currency}".strip()
    if salary_to:
        return f"до {salary_to} {currency}".strip()
    return "по договорённости"


def _json_snippet(value: Any) -> str:
    """JSON-представление результата с ограничением длины."""
    text = json.dumps(value, ensure_ascii=False, indent=2, default=str)
    if len(text) > MAX_RAW_RESULT_CHARS:
        return text[:MAX_RAW_RESULT_CHARS] + "\n... (результат обрезан)"
    return text


def _format_search(index: int, item: dict, result: dict) -> list[str]:
    """Выборка поиска: id вакансий, количество и детали для сверки ссылок."""
    vacancies = result.get("vacancies") or []
    ids = [str(v.get("id")) for v in vacancies if v.get("id") is not None]
    lines = [
        f"### {item['tool']} #{index}: выборка search_id={result.get('search_id')}",
        (
            "- total (всего найдено): "
            f"{result.get('total')}; count (вакансий в выборке): "
            f"{result.get('count')}; has_more: {result.get('has_more')}"
        ),
        f"- id вакансий в выборке ({len(ids)}): {', '.join(ids) or '—'}",
        "- Детали выборки (id | название | компания | город | зарплата | опыт | ссылка):",
    ]
    for vacancy in vacancies[:MAX_DETAILED_VACANCIES]:
        lines.append(
            "  - "
            f"id={vacancy.get('id')} | {vacancy.get('title') or '—'} | "
            f"{vacancy.get('company') or '—'} | {vacancy.get('town') or '—'} | "
            f"{_salary_text(vacancy.get('salary'))} | "
            f"{vacancy.get('experience') or '—'} | "
            f"{vacancy.get('link') or '—'}"
        )
    if len(vacancies) > MAX_DETAILED_VACANCIES:
        lines.append(
            f"  - ... ещё {len(vacancies) - MAX_DETAILED_VACANCIES} вакансий; "
            "полный список id приведён выше."
        )
    return lines


def _format_salary_stats(index: int, item: dict, result: dict) -> list[str]:
    """Расчёт зарплат: число наблюдений, медиана, диапазон и разбивка."""
    arguments = item.get("arguments")
    search_id = arguments.get("search_id") if isinstance(arguments, dict) else None
    lines = [
        f"### {item['tool']} #{index}: search_id={search_id}",
        (
            "- sample_size (число наблюдений с указанной зарплатой): "
            f"{result.get('sample_size')}"
        ),
        f"- salary_min: {result.get('salary_min')}",
        f"- salary_median: {result.get('salary_median')}",
        f"- salary_max: {result.get('salary_max')}",
        "- by_experience (число наблюдений и медиана по опыту):",
        _json_snippet(result.get("by_experience") or {}),
    ]
    return lines


def _format_item(index: int, item: dict) -> list[str]:
    """Отформатировать один результат инструмента."""
    tool = item["tool"]
    result = item["result"]
    arguments = item.get("arguments")
    if tool == "search_vacancies" and isinstance(result, dict):
        return _format_search(index, item, result)
    if tool == "salary_stats" and isinstance(result, dict):
        return _format_salary_stats(index, item, result)

    lines = [f"### {tool} #{index}"]
    if arguments is not None:
        lines.append(f"- Аргументы: {_json_snippet(arguments)}")
    lines.append(_json_snippet(result))
    return lines


def format_evidence(evidence: list[dict]) -> str:
    """Собрать текстовый блок с исходными данными для ревьюера."""
    if not evidence:
        return (
            "# Исходные данные инструментов\n"
            "Инструменты не вызывались — исходных результатов поиска и расчётов "
            "нет. Не придумывай числа и не требуй их, если ответ их не содержит."
        )

    lines = [
        "# Исходные данные инструментов",
        (
            "Первичные результаты поиска и расчёты — источник истины для "
            "проверки чисел, размера выборки и выводов аналитика."
        ),
    ]
    for index, item in enumerate(evidence, 1):
        lines.extend(_format_item(index, item))
        lines.append("")
    return "\n".join(lines).rstrip()


def build_evidence(messages: list[Any] | None) -> str:
    """Собрать блок исходных данных инструментов из истории сообщений."""
    return format_evidence(collect_tool_evidence(messages))
