"""Узлы ветки проведения мок-собеседования.

``questions_loader`` находит материалы через Tavily и извлекает контент,
``questions_planner`` формирует пул вопросов по темам,
``interviewer_prepare`` сохраняет текущий вопрос в состоянии, ``interviewer``
приостанавливает граф через ``interrupt()``, ``answer_evaluator`` оценивает
ответы, а ``coach`` выбирает follow-up, следующий вопрос или завершение.
``final_report`` формирует итоговый отчёт, ``session_save`` сохраняет его
в SQLite, ``smalltalk`` отвечает статичным сообщением.
"""

import json
import logging
import re
import sqlite3
import uuid
from datetime import datetime, timezone

from langgraph.types import interrupt

from hr_mas.config import DEFAULT_MODEL
from hr_mas.interaction import INTERRUPT_TYPE_INTERVIEW_QUESTION
from hr_mas.llm import LlmResponse, llm_call
from hr_mas.prompts import (
    answer_evaluator_prompt,
    final_report_prompt,
    questions_loader_select_prompt,
    questions_planner_prompt,
)
from hr_mas.schemas import (
    AnswerEvaluation,
    FinalReport,
    QuestionSelection,
    QuestionsPlan,
    QuestionTopic,
)
from hr_mas.state import AgentState
from hr_mas.storage import SESSIONS_DB_PATH

logger = logging.getLogger(__name__)

INTERVIEW_STATUS_ACTIVE = "active"
INTERVIEW_STATUS_USER_EXIT = "user_exit"
INTERVIEW_STATUS_COMPLETED = "completed"

EXIT_KEYWORDS = {
    "выход",
    "стоп",
    "exit",
    "quit",
    "q",
    "пока",
    "завершить",
    "конец",
    "отмена",
    "cancel",
}
DONT_KNOW_ANSWERS = {
    "не знаю",
    "не знаю совсем",
    "хз",
    "без понятия",
    "понятия не имею",
}

QUESTIONS_SEARCH_LIMIT = 15
QUESTIONS_SELECT_LIMIT = 5
MAX_SELECTION_SNIPPET_CHARS = 2000
DEFAULT_TOTAL_QUESTIONS = 7
FALLBACK_QUESTIONS_LIMIT = DEFAULT_TOTAL_QUESTIONS
FALLBACK_QUESTIONS_NOTE = (
    "Не удалось сформировать план вопросов моделью; "
    "использован резервный набор вопросов."
)
GENERIC_FALLBACK_QUESTIONS = (
    "Расскажите о вашем опыте работы{position}{level_suffix}.",
    "Приведите пример самой сложной профессиональной задачи, "
    "которую вы решали{position}.",
    "Какие профессиональные достижения{position} вы считаете ключевыми?",
    "Как вы действуете, если задача требует нестандартного подхода?",
    "Как вы проверяете качество своей работы?",
    "Расскажите о случае, когда вам пришлось быстро освоить новый "
    "инструмент или технологию.",
    "Как вы выстраиваете взаимодействие с коллегами для достижения "
    "общего результата?",
)
MAX_PLANNER_DOCUMENT_CHARS = 6000
MAX_REPORT_ANSWER_CHARS = 2000
MAX_REPORT_REASONING_CHARS = 500
LLM_KNOWLEDGE_NOTE = (
    "Вопросы сформированы на основе собственных знаний LLM, "
    "без актуальных обновлений."
)

COACH_ACTIONS = ("follow_up", "next", "pause", "complete")


def _base_update(state: AgentState, content: str, **updates) -> dict:
    """Добавить assistant-сообщение и сохранить статус интервью."""
    new_messages = (
        [{"role": "assistant", "content": content}] if content else []
    )
    status = state.get("interview_status") or INTERVIEW_STATUS_ACTIVE
    return {
        "messages": new_messages,
        "interview_status": status,
        **updates,
    }


def _with_user_message(
    state: AgentState,
    question: str,
    answer: str,
    **updates,
) -> dict:
    """Добавить в историю вопрос интервьюера и ответ пользователя."""
    return {
        "messages": [
            {"role": "assistant", "content": question},
            {"role": "user", "content": answer},
        ],
        "interview_status": INTERVIEW_STATUS_ACTIVE,
        **updates,
    }


def _ranked_questions(state: AgentState) -> list[dict]:
    """Вернуть вопросы по темам или собрать их из запасных полей."""
    grouped = state.get("questions_by_topic") or []
    if grouped:
        flattened = []
        for group in grouped:
            if not isinstance(group, dict):
                continue
            topic = str(group.get("topic") or "").strip()
            for question in group.get("questions") or []:
                text = (
                    question.get("text")
                    if isinstance(question, dict)
                    else question
                )
                text = str(text or "").strip()
                if text:
                    flattened.append({"text": text, "topic": topic})
        if flattened:
            return flattened

    ranked = state.get("ranked_questions") or []
    if ranked:
        return list(ranked)

    return _fallback_questions(state)


def _plan_questions(state: AgentState) -> list[dict]:
    """Вернуть плоский план вопросов с question_id и темой."""
    plan = state.get("interview_plan") or {}
    plan_questions = plan.get("questions") if isinstance(plan, dict) else []
    result = []
    for index, raw in enumerate(plan_questions or [], start=1):
        if isinstance(raw, dict):
            text = str(raw.get("text") or "").strip()
            topic = str(raw.get("topic") or "").strip()
            question_id = str(
                raw.get("question_id") or f"q{index}"
            ).strip()
        else:
            text = str(raw or "").strip()
            topic = ""
            question_id = f"q{index}"
        if text:
            result.append(
                {
                    "question_id": question_id,
                    "text": text,
                    "topic": topic,
                }
            )
    if result:
        return result

    fallback = []
    for index, raw in enumerate(_ranked_questions(state), start=1):
        text = str(raw.get("text") or "").strip()
        if not text:
            continue
        fallback.append(
            {
                "question_id": str(raw.get("question_id") or f"q{index}"),
                "text": text,
                "topic": str(raw.get("topic") or ""),
            }
        )
    return fallback


def _mcp_content_to_str(result) -> str:
    """MCP возвращает list[Content] — склеиваем в одну строку."""
    if isinstance(result, list):
        parts = []
        for item in result:
            if hasattr(item, "text"):
                parts.append(item.text)
            elif isinstance(item, dict) and "text" in item:
                parts.append(item["text"])
            else:
                parts.append(str(item))
        return "\n".join(parts)
    if hasattr(result, "text"):
        return result.text
    return str(result)


async def _call_mcp_json(mcp_client, tool_name: str, arguments: dict) -> dict:
    """Вызвать MCP-тул и распарсить его JSON-ответ."""
    result = await mcp_client.call_mcp_tool(tool_name, arguments)
    raw = _mcp_content_to_str(result).strip()
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f"{tool_name} вернул не объект JSON")
    return data


def _requirements_for_questions(
    state: AgentState,
) -> tuple[str, str, list[str], list[str]]:
    """Достать роль, уровень, навыки и темы из состояния."""
    requirements = state.get("requirements") or {}
    brief = state.get("interview_brief") or {}

    def _as_list(value) -> list[str]:
        if not value:
            return []
        if isinstance(value, (list, tuple, set)):
            return [str(item) for item in value]
        return [str(value)]

    role = str(requirements.get("role") or brief.get("role") or "").strip()
    level = str(requirements.get("level") or brief.get("level") or "").strip()
    skills = _as_list(requirements.get("skills"))
    topics = _as_list(requirements.get("topics"))
    return role, level, skills, topics


def _fallback_questions(
    state: AgentState,
    limit: int = FALLBACK_QUESTIONS_LIMIT,
) -> list[dict]:
    """Собрать резервные вопросы по требованиям без вызова LLM.

    Сначала используются темы и навыки из requirements, затем — общие
    профессиональные вопросы. Fallback не привязан к Python и подходит
    для специальности из запроса.
    """
    role, level, skills, topics = _requirements_for_questions(state)
    limit = max(1, int(limit))
    position = f" на позиции «{role}»" if role else ""
    level_suffix = f", уровень {level}" if level else ""

    candidates: list[tuple[str, str]] = []
    for topic in topics:
        topic = topic.strip()
        if topic:
            candidates.append(
                (
                    topic,
                    f"Расскажите, как вы применяли знания по теме "
                    f"«{topic}» на практике.",
                )
            )
    for skill in skills:
        skill = skill.strip()
        if skill:
            candidates.append(
                (
                    skill,
                    f"Приведите пример практического применения навыка "
                    f"«{skill}».",
                )
            )
    for template in GENERIC_FALLBACK_QUESTIONS:
        candidates.append(
            (
                "Опыт",
                template.format(position=position, level_suffix=level_suffix),
            )
        )

    result: list[dict] = []
    seen: set[str] = set()
    for topic, text in candidates:
        normalized = " ".join(text.casefold().split())
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        result.append(
            {
                "text": text,
                "topic": topic or "Опыт",
                "difficulty": level or "middle",
                "source": "vacancy_skills",
            }
        )
        if len(result) >= limit:
            break
    return result


def _fallback_question_groups(
    state: AgentState,
    limit: int = FALLBACK_QUESTIONS_LIMIT,
) -> list[dict]:
    """Сгруппировать резервные вопросы в формат ``questions_by_topic``."""
    groups: list[dict] = []
    by_topic: dict[str, dict] = {}
    for question in _fallback_questions(state, limit):
        topic = question["topic"]
        group = by_topic.get(topic)
        if group is None:
            group = {"topic": topic, "questions": []}
            by_topic[topic] = group
            groups.append(group)
        group["questions"].append({"text": question["text"]})
    return groups


def _build_selection_user_content(
    role: str,
    level: str,
    skills: list[str],
    topics: list[str],
    query: str,
    results: list[dict],
) -> str:
    """Сформировать пользовательский промпт с кандидатами для отбора."""
    lines = [
        f"Роль: {role}",
        f"Уровень: {level}",
        f"Навыки: {', '.join(skills) or 'не указаны'}",
        f"Темы: {', '.join(topics) or 'не указаны'}",
        f"Поисковый запрос: {query}",
        "",
        "Результаты веб-поиска:",
    ]
    for index, item in enumerate(results, start=1):
        content = str(item.get("content") or "").strip()
        if len(content) > MAX_SELECTION_SNIPPET_CHARS:
            content = content[:MAX_SELECTION_SNIPPET_CHARS] + "..."
        lines.extend(
            [
                f"[{index}] {item.get('title') or 'Без названия'}",
                f"URL: {item.get('url') or ''}",
                content,
                "",
            ]
        )
    return "\n".join(lines).strip()


def _select_search_results(
    results: list[dict],
    selected_indices,
    limit: int = QUESTIONS_SELECT_LIMIT,
) -> list[dict]:
    """Оставить валидные выборы LLM и добрать недостающие до лимита."""
    selected_positions: list[int] = []
    for raw_index in selected_indices or []:
        try:
            position = int(raw_index) - 1
        except (TypeError, ValueError):
            continue
        if (
            0 <= position < len(results)
            and position not in selected_positions
        ):
            selected_positions.append(position)
        if len(selected_positions) >= limit:
            break

    if not selected_positions:
        return []

    target = min(limit, len(results))
    if len(selected_positions) < target:
        for position in range(len(results)):
            if position not in selected_positions:
                selected_positions.append(position)
            if len(selected_positions) >= target:
                break

    return [results[position] for position in selected_positions]


async def questions_loader(state: AgentState, mcp_client) -> dict:
    """Найти 15 результатов Tavily, отобрать 5 LLM и извлечь их контент."""
    logger.info("Вызвана нода: questions_loader")
    role, level, skills, topics = _requirements_for_questions(state)
    if not role or not level:
        logger.warning(
            "questions_loader: не указаны роль или уровень — пропускаю поиск"
        )
        return _base_update(state, "", question_documents=[])

    query = f"{role} {level} interview questions"
    logger.info("questions_loader: поиск вопросов: %s", query)
    try:
        search_data = await _call_mcp_json(
            mcp_client,
            "web_search",
            {
                "query": query,
                "max_results": QUESTIONS_SEARCH_LIMIT,
            },
        )
    except Exception as exc:
        logger.warning("questions_loader: веб-поиск не выполнен: %s", exc)
        return _base_update(state, "", question_documents=[])

    results = [
        item
        for item in (search_data.get("results") or [])
        if isinstance(item, dict)
        and item.get("url")
        and item.get("content")
    ][:QUESTIONS_SEARCH_LIMIT]
    if not results:
        logger.warning("questions_loader: веб-поиск не вернул результатов")
        return _base_update(state, "", question_documents=[])
    logger.info(
        "questions_loader: получено результатов поиска: %d", len(results)
    )

    dialog = [
        {"role": "system", "content": questions_loader_select_prompt},
        {
            "role": "user",
            "content": _build_selection_user_content(
                role, level, skills, topics, query, results
            ),
        },
    ]
    model = state.get("models", {}).get("questions_loader", DEFAULT_MODEL)
    try:
        llm_result: LlmResponse = llm_call(
            dialog, structure=QuestionSelection, model=model
        )
    except Exception as exc:
        logger.warning(
            "questions_loader: LLM не отобрал результаты: %s", exc
        )
        return _base_update(state, "", question_documents=[])

    metrics = {
        "input_tokens": llm_result.input_tokens,
        "output_tokens": llm_result.output_tokens,
        "price": llm_result.price,
        "llm_elapsed_time": llm_result.elapsed_ms,
    }
    selection = llm_result.response
    if isinstance(selection, QuestionSelection):
        selection = selection.model_dump()
    selected_indices = (
        selection.get("selected_indices") if isinstance(selection, dict) else []
    )
    selected = _select_search_results(results, selected_indices or [])
    if not selected:
        logger.warning(
            "questions_loader: LLM не вернул валидных номеров результатов"
        )
        return _base_update(state, "", question_documents=[], **metrics)

    urls = [item["url"] for item in selected]
    logger.info("questions_loader: LLM выбрал URL: %s", urls)
    try:
        extract_data = await _call_mcp_json(
            mcp_client, "web_extract", {"urls": urls}
        )
    except Exception as exc:
        logger.warning("questions_loader: extract не выполнен: %s", exc)
        return _base_update(state, "", question_documents=[], **metrics)

    extracted: dict[str, dict] = {}
    for item in extract_data.get("results") or []:
        if not isinstance(item, dict):
            continue
        url = item.get("url") or ""
        content = (item.get("content") or "").strip()
        if url and content:
            extracted[url] = {
                "content": content,
                "title": item.get("title") or "",
            }

    documents = []
    for item in selected:
        url = item.get("url") or ""
        found = extracted.get(url)
        if not found:
            continue
        documents.append(
            {
                "title": item.get("title") or found.get("title") or "",
                "url": url,
                "content": found["content"],
            }
        )

    if not documents:
        logger.warning(
            "questions_loader: extract не вернул детальный контент"
        )
    else:
        logger.info(
            "questions_loader: получено документов: %d", len(documents)
        )

    return _base_update(
        state,
        "",
        question_documents=documents,
        **metrics,
    )


def _planner_context(state: AgentState):
    """Собрать контекст требований для планировщика."""
    role, level, skills, topics = _requirements_for_questions(state)
    requirements = state.get("requirements") or {}
    brief = state.get("interview_brief") or {}
    has_requirements = bool(requirements) or bool(brief)

    raw_total = (
        requirements.get("total_questions")
        or brief.get("total_questions")
        or DEFAULT_TOTAL_QUESTIONS
    )
    try:
        total = max(1, int(raw_total))
    except (TypeError, ValueError):
        total = DEFAULT_TOTAL_QUESTIONS
    return role, level, skills, topics, has_requirements, total


def _planner_documents(state: AgentState) -> list[dict]:
    """Достать документы веб-поиска с непустым контентом."""
    documents = state.get("question_documents") or []
    return [
        doc
        for doc in documents
        if isinstance(doc, dict) and str(doc.get("content") or "").strip()
    ]


def _build_planner_user_content(
    role: str,
    level: str,
    skills: list[str],
    requirement_topics: list[str],
    total: int,
    documents: list[dict],
    source: str,
    user_input: str,
) -> str:
    """Сформировать пользовательский промпт с контекстом для плана."""
    source_labels = {
        "web": "материалы веб-поиска",
        "requirements": "требования",
        "llm_knowledge": "собственные знания LLM",
        "fallback": "резервные вопросы",
    }
    lines = [
        f"Роль: {role or 'не указана'}",
        f"Уровень: {level or 'не указан'}",
        f"Нужно вопросов: {total}",
        f"Навыки: {', '.join(skills) or 'не указаны'}",
        f"Темы из требований: {', '.join(requirement_topics) or 'не указаны'}",
        f"Запрос пользователя: {user_input or 'не указан'}",
        f"Источник: {source_labels.get(source, source)}",
        "",
    ]

    if documents:
        lines.append("Материалы веб-поиска:")
        for index, document in enumerate(documents, start=1):
            title = str(document.get("title") or "Без названия").strip()
            content = str(document.get("content") or "").strip()
            if len(content) > MAX_PLANNER_DOCUMENT_CHARS:
                content = content[:MAX_PLANNER_DOCUMENT_CHARS] + "..."
            lines.extend(
                [
                    f"--- Документ {index}: {title} ---",
                    content,
                    "",
                ]
            )
    elif source == "requirements":
        lines.append(
            "Материалы веб-поиска отсутствуют. "
            "Сформируй вопросы на основе требований."
        )
    else:
        lines.append(
            "Материалы веб-поиска и требования отсутствуют. "
            "Сформируй вопросы на основе собственных знаний."
        )

    return "\n".join(lines).strip()


def _normalize_question_topics(
    plan: dict,
    target: int,
) -> list[dict]:
    """Привести темы и вопросы LLM к формату состояния."""
    raw_topics = plan.get("topics") if isinstance(plan, dict) else []
    topics_out: list[dict] = []
    by_topic: dict[str, dict] = {}

    for raw_topic in raw_topics or []:
        if isinstance(raw_topic, QuestionTopic):
            raw_topic = raw_topic.model_dump()
        if not isinstance(raw_topic, dict):
            continue

        topic = str(raw_topic.get("topic") or "").strip() or "Общие вопросы"
        questions: list[dict] = []
        for raw_question in raw_topic.get("questions") or []:
            text = (
                raw_question.get("text")
                if isinstance(raw_question, dict)
                else raw_question
            )
            text = str(text or "").strip()
            if text:
                questions.append({"text": text})

        if not questions:
            continue
        if topic in by_topic:
            by_topic[topic]["questions"].extend(questions)
        else:
            group = {"topic": topic, "questions": questions}
            by_topic[topic] = group
            topics_out.append(group)

    total = sum(len(group["questions"]) for group in topics_out)
    while total > target:
        index = max(
            range(len(topics_out)),
            key=lambda i: (len(topics_out[i]["questions"]), i),
        )
        topics_out[index]["questions"].pop()
        total -= 1
        if not topics_out[index]["questions"]:
            topics_out.pop(index)

    return topics_out


def _planner_plan(
    role: str,
    level: str,
    topics_out: list[dict],
    source: str,
    freshness_note: str,
) -> dict:
    """Собрать метаданные плана для состояния."""
    questions = []
    for group in topics_out:
        for question in group["questions"]:
            questions.append(
                {
                    "question_id": f"q{len(questions) + 1}",
                    "text": question["text"],
                    "topic": group["topic"],
                }
            )
    return {
        "role": role,
        "level": level,
        "topics": [group["topic"] for group in topics_out],
        "questions": questions,
        "total_questions": len(questions),
        "questions_source": source,
        "freshness_note": freshness_note,
    }


def _fallback_plan_update(
    state: AgentState,
    role: str,
    level: str,
    requested_total: int,
    metrics: dict | None = None,
) -> dict:
    """Собрать согласованный резервный план без вызова LLM."""
    limit = min(FALLBACK_QUESTIONS_LIMIT, max(1, requested_total))
    topics_out = _fallback_question_groups(state, limit)
    ranked_questions = [
        {"text": question["text"], "topic": group["topic"]}
        for group in topics_out
        for question in group["questions"]
    ]
    raw_questions = [question["text"] for question in ranked_questions]
    interview_plan = _planner_plan(
        role,
        level,
        topics_out,
        "fallback",
        FALLBACK_QUESTIONS_NOTE,
    )
    update = _base_update(
        state,
        FALLBACK_QUESTIONS_NOTE,
        interview_plan=interview_plan,
        questions_by_topic=topics_out,
        ranked_questions=ranked_questions,
        raw_questions=raw_questions,
        current_question_idx=0,
        current_follow_up_idx=0,
    )
    if metrics:
        update.update(metrics)
    return update


def questions_planner(state: AgentState) -> dict:
    """Сформировать пул вопросов по темам и передать его interviewer."""
    logger.info("Вызвана нода: questions_planner")
    (
        role,
        level,
        skills,
        requirement_topics,
        has_requirements,
        requested_total,
    ) = _planner_context(state)
    documents = _planner_documents(state)
    if documents:
        source = "web"
    elif has_requirements:
        source = "requirements"
    else:
        source = "llm_knowledge"

    freshness_note = (
        LLM_KNOWLEDGE_NOTE if source == "llm_knowledge" else ""
    )
    user_content = _build_planner_user_content(
        role,
        level,
        skills,
        requirement_topics,
        requested_total,
        documents,
        source,
        str(state.get("user_input") or ""),
    )
    dialog = [
        {"role": "system", "content": questions_planner_prompt},
        {"role": "user", "content": user_content},
    ]
    model = state.get("models", {}).get("questions_planner", DEFAULT_MODEL)

    try:
        llm_result: LlmResponse = llm_call(
            dialog, structure=QuestionsPlan, model=model
        )
    except Exception as exc:
        logger.warning(
            "questions_planner: LLM не сформировал план: %s", exc
        )
        return _fallback_plan_update(
            state, role, level, requested_total
        )

    metrics = {
        "input_tokens": llm_result.input_tokens,
        "output_tokens": llm_result.output_tokens,
        "price": llm_result.price,
        "llm_elapsed_time": llm_result.elapsed_ms,
    }
    plan = llm_result.response
    if isinstance(plan, QuestionsPlan):
        plan = plan.model_dump()

    topics_out = _normalize_question_topics(plan, requested_total)
    ranked_questions = [
        {"text": question["text"], "topic": group["topic"]}
        for group in topics_out
        for question in group["questions"]
    ]
    raw_questions = [question["text"] for question in ranked_questions]
    actual_total = len(ranked_questions)

    if not actual_total:
        logger.warning(
            "questions_planner: LLM не вернул ни одного вопроса"
        )
        return _fallback_plan_update(
            state, role, level, requested_total, metrics
        )
    if actual_total < requested_total:
        logger.warning(
            "questions_planner: получено %d вопросов вместо %d",
            actual_total,
            requested_total,
        )

    interview_plan = _planner_plan(
        role, level, topics_out, source, freshness_note
    )
    logger.info(
        "questions_planner: тем=%d, вопросов=%d, источник=%s",
        len(topics_out),
        actual_total,
        source,
    )
    message = freshness_note if source == "llm_knowledge" else ""
    return _base_update(
        state,
        message,
        interview_plan=interview_plan,
        questions_by_topic=topics_out,
        ranked_questions=ranked_questions,
        raw_questions=raw_questions,
        current_question_idx=0,
        current_follow_up_idx=0,
        **metrics,
    )


def _is_exit_command(answer: str) -> bool:
    """Проверить, является ли ответ командой выхода."""
    normalized = str(answer or "").strip().casefold().strip(".!?…")
    return normalized in EXIT_KEYWORDS


def _normalize_answer_text(answer: str) -> str:
    """Привести ответ к виду для проверки явного «не знаю»."""
    return " ".join(
        re.sub(r"[^\w\s]", " ", str(answer or "").casefold()).split()
    )


def _is_explicit_dont_know(answer: str) -> bool:
    """Распознать явное «не знаю»."""
    return _normalize_answer_text(answer) in DONT_KNOW_ANSWERS


def _normalize_answer_evaluation(
    evaluation,
    answer: str,
    follow_up_idx: int,
) -> dict:
    """Применить к оценке правила по «не знаю» и follow-up."""
    if isinstance(evaluation, AnswerEvaluation):
        evaluation = evaluation.model_dump()
    if not isinstance(evaluation, dict):
        evaluation = {}

    evaluation = dict(evaluation)
    defaults = {
        "score": 0,
        "confidence": "low",
        "is_dont_know": False,
        "is_off_topic": False,
        "needs_follow_up": False,
        "needs_hint": False,
        "follow_up_question": "",
        "strengths": [],
        "gaps": [],
        "reasoning": "",
    }
    for key, value in defaults.items():
        evaluation.setdefault(key, value)

    if _is_explicit_dont_know(answer):
        evaluation["is_dont_know"] = True

    if evaluation.get("is_dont_know"):
        evaluation["confidence"] = "low"
        evaluation["needs_follow_up"] = False

    if (
        int(evaluation.get("score") or 0) >= 4
        and evaluation.get("confidence") == "high"
    ):
        evaluation["needs_follow_up"] = False

    if follow_up_idx >= 2:
        evaluation["needs_follow_up"] = False

    if evaluation.get("needs_follow_up") and not str(
        evaluation.get("follow_up_question") or ""
    ).strip():
        evaluation["needs_follow_up"] = False

    if not evaluation.get("needs_follow_up"):
        evaluation["follow_up_question"] = ""

    return evaluation


def _build_evaluation_user_content(
    role: str,
    level: str,
    skills: list[str],
    topic: str,
    follow_up_idx: int,
    question: str,
    answer: str,
) -> str:
    """Сформировать пользовательский промпт для оценки ответа."""
    return "\n".join(
        [
            f"Роль: {role or 'не указана'}",
            f"Уровень: {level or 'не указан'}",
            f"Навыки: {', '.join(skills) or 'не указаны'}",
            f"Тема: {topic or 'не указана'}",
            f"Номер follow-up: {follow_up_idx}",
            f"Вопрос: {question or 'не указан'}",
            "",
            "Ответ кандидата:",
            answer or "",
        ]
    )


def interviewer_prepare(state: AgentState) -> dict:
    """Подготовить вопрос и сохранить его текст и индекс в состоянии.

    Выполняется до ``interrupt()``, поэтому в снимке приостановленного графа
    уже есть вопрос и индекс. ``interviewer`` после возобновления перечитает
    эти поля из состояния.
    """
    logger.info("Вызвана нода: interviewer_prepare")
    questions = _plan_questions(state)
    question_idx = int(state.get("current_question_idx") or 0)
    follow_up_idx = int(state.get("current_follow_up_idx") or 0)

    if question_idx < 0:
        question_idx = 0
    if question_idx >= len(questions):
        logger.info("interviewer_prepare: вопросы в плане закончились")
        return _base_update(
            state,
            "",
            interview_status=INTERVIEW_STATUS_COMPLETED,
            coach_action="complete",
        )

    main_question = questions[question_idx]
    is_follow_up = follow_up_idx > 0
    if is_follow_up:
        evaluation = state.get("last_evaluation") or {}
        question = str(evaluation.get("follow_up_question") or "").strip()
        if not question:
            question = main_question["text"]
        question_id = f"{main_question['question_id']}_f{follow_up_idx}"
    else:
        question = main_question["text"]
        question_id = main_question["question_id"]

    topic = str(main_question.get("topic") or "")
    logger.info(
        "interviewer_prepare: вопрос=%s follow_up=%s (%s)",
        question_id,
        is_follow_up,
        question,
    )
    return _base_update(
        state,
        "",
        interview_status=INTERVIEW_STATUS_ACTIVE,
        current_question_idx=question_idx,
        current_follow_up_idx=follow_up_idx,
        last_question=question,
        last_question_id=question_id,
        last_question_topic=topic,
        last_is_follow_up=is_follow_up,
    )


def interviewer(state: AgentState) -> dict:
    """HITL-нода: приостановить граф на вопросе и получить ответ через resume."""
    logger.info("Вызвана нода: interviewer")
    if state.get("interview_status") in (
        INTERVIEW_STATUS_COMPLETED,
        INTERVIEW_STATUS_USER_EXIT,
    ):
        return {"messages": []}

    question = str(state.get("last_question") or "")
    if not question:
        logger.warning("interviewer: вопрос не подготовлен")
        return _base_update(
            state,
            "",
            interview_status=INTERVIEW_STATUS_COMPLETED,
            coach_action="complete",
        )

    question_id = str(state.get("last_question_id") or "")
    topic = str(state.get("last_question_topic") or "")
    is_follow_up = bool(state.get("last_is_follow_up"))
    question_idx = int(state.get("current_question_idx") or 0)
    follow_up_idx = int(state.get("current_follow_up_idx") or 0)

    logger.info(
        "interviewer: вопрос=%s follow_up=%s", question_id, is_follow_up
    )
    answer = interrupt(
        {
            "type": INTERRUPT_TYPE_INTERVIEW_QUESTION,
            "question": question,
            "question_id": question_id,
            "topic": topic,
            "is_follow_up": is_follow_up,
            "question_idx": question_idx,
            "follow_up_idx": follow_up_idx,
        }
    )
    answer = "" if answer is None else str(answer)

    updates = {
        "last_question": question,
        "last_question_id": question_id,
        "last_question_topic": topic,
        "last_is_follow_up": is_follow_up,
        "last_answer": answer,
    }
    if _is_exit_command(answer):
        logger.info("interviewer: пользователь завершил интервью")
        return _with_user_message(
            state,
            question,
            answer,
            interview_status=INTERVIEW_STATUS_USER_EXIT,
            coach_action="complete",
            **updates,
        )

    return _with_user_message(state, question, answer, **updates)


def answer_evaluator(state: AgentState) -> dict:
    """LLM-нода: оценить ответ кандидата и сохранить историю."""
    logger.info("Вызвана нода: answer_evaluator")
    role, level, skills, _ = _requirements_for_questions(state)
    question = str(state.get("last_question") or "")
    answer = str(state.get("last_answer") or "")
    topic = str(state.get("last_question_topic") or "")
    follow_up_idx = int(state.get("current_follow_up_idx") or 0)

    dialog = [
        {"role": "system", "content": answer_evaluator_prompt},
        {
            "role": "user",
            "content": _build_evaluation_user_content(
                role,
                level,
                skills,
                topic,
                follow_up_idx,
                question,
                answer,
            ),
        },
    ]
    model = state.get("models", {}).get("answer_evaluator", DEFAULT_MODEL)
    llm_result: LlmResponse = llm_call(
        dialog, structure=AnswerEvaluation, model=model
    )
    evaluation = _normalize_answer_evaluation(
        llm_result.response, answer, follow_up_idx
    )

    record = {
        "question_id": str(state.get("last_question_id") or ""),
        "question": question,
        "answer": answer,
        "is_follow_up": bool(state.get("last_is_follow_up")),
        "topic": topic,
        "follow_up_idx": follow_up_idx,
        "evaluation": evaluation,
    }
    answers = list(state.get("interview_answers") or [])
    answers.append(record)
    logger.info(
        "answer_evaluator: score=%s confidence=%s needs_follow_up=%s",
        evaluation.get("score"),
        evaluation.get("confidence"),
        evaluation.get("needs_follow_up"),
    )
    return _base_update(
        state,
        "",
        last_evaluation=evaluation,
        interview_answers=answers,
        input_tokens=llm_result.input_tokens,
        output_tokens=llm_result.output_tokens,
        price=llm_result.price,
        llm_elapsed_time=llm_result.elapsed_ms,
    )


def coach(state: AgentState) -> dict:
    """Логическая нода: выбрать follow-up, следующий вопрос или завершение."""
    logger.info("Вызвана нода: coach")
    status = state.get("interview_status") or INTERVIEW_STATUS_ACTIVE
    if status in (INTERVIEW_STATUS_USER_EXIT, INTERVIEW_STATUS_COMPLETED):
        return _base_update(
            state,
            "",
            coach_action="complete",
            interview_status=status,
        )

    questions = _plan_questions(state)
    question_idx = int(state.get("current_question_idx") or 0)
    follow_up_idx = int(state.get("current_follow_up_idx") or 0)
    evaluation = state.get("last_evaluation") or {}
    needs_follow_up = bool(evaluation.get("needs_follow_up"))

    if needs_follow_up and follow_up_idx < 2:
        logger.info("coach: follow_up на вопрос %s", question_idx)
        return _base_update(
            state,
            "",
            coach_action="follow_up",
            current_question_idx=question_idx,
            current_follow_up_idx=follow_up_idx + 1,
        )

    next_idx = question_idx + 1
    if next_idx >= len(questions):
        logger.info("coach: вопросы закончились")
        return _base_update(
            state,
            "",
            coach_action="complete",
            current_question_idx=len(questions),
            current_follow_up_idx=0,
            interview_status=INTERVIEW_STATUS_COMPLETED,
        )

    logger.info("coach: next -> вопрос %s", next_idx)
    return _base_update(
        state,
        "",
        coach_action="next",
        current_question_idx=next_idx,
        current_follow_up_idx=0,
    )


def _report_metrics(
    answers: list[dict],
) -> tuple[float, int, dict[str, float]]:
    """Посчитать средний балл и средние по темам по всем ответам."""
    scores: list[float] = []
    by_topic_scores: dict[str, list[float]] = {}
    for record in answers:
        if not isinstance(record, dict):
            continue
        evaluation = record.get("evaluation") or {}
        try:
            score = float(evaluation.get("score") or 0)
        except (TypeError, ValueError):
            score = 0.0
        scores.append(score)
        topic = str(record.get("topic") or "Без темы").strip() or "Без темы"
        by_topic_scores.setdefault(topic, []).append(score)

    avg_score = round(sum(scores) / len(scores), 2) if scores else 0.0
    by_topic = {
        topic: round(sum(values) / len(values), 2)
        for topic, values in by_topic_scores.items()
    }
    return avg_score, len(scores), by_topic


def _partial_report_note(status: str, total_answered: int) -> str:
    """Сформировать пометку о досрочном завершении или отсутствии ответов."""
    notes = []
    if status == INTERVIEW_STATUS_USER_EXIT:
        notes.append("Интервью завершено досрочно по команде пользователя.")
    if total_answered == 0:
        notes.append("Ответов на вопросы не получено.")
    return " ".join(notes)


def _string_items(value) -> list[str]:
    """Привести поле отчёта к списку непустых строк."""
    if not value:
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    return [str(item).strip() for item in value if str(item).strip()]


def _format_items(items) -> str:
    """Склеить список для текстового представления."""
    return "; ".join(_string_items(items))


def _build_final_report_user_content(
    role: str,
    level: str,
    skills: list[str],
    requirement_topics: list[str],
    status: str,
    avg_score: float,
    total_answered: int,
    by_topic: dict[str, float],
    answers: list[dict],
) -> str:
    """Сформировать пользовательский промпт для итогового отчёта."""
    topic_text = ", ".join(
        f"{topic}: {score}" for topic, score in by_topic.items()
    )
    lines = [
        f"Роль: {role or 'не указана'}",
        f"Уровень: {level or 'не указан'}",
        f"Навыки: {', '.join(skills) or 'не указаны'}",
        f"Темы требований: {', '.join(requirement_topics) or 'не указаны'}",
        f"Статус интервью: {status}",
        f"Средний балл: {avg_score}",
        f"Ответов: {total_answered}",
        f"Средние по темам: {topic_text or 'нет данных'}",
        "",
        "Ответы кандидата:",
    ]
    if not answers:
        lines.append("Ответов нет.")
        return "\n".join(lines).strip()

    for index, record in enumerate(answers, start=1):
        if not isinstance(record, dict):
            continue
        evaluation = record.get("evaluation") or {}
        answer = str(record.get("answer") or "").strip()
        if len(answer) > MAX_REPORT_ANSWER_CHARS:
            answer = answer[:MAX_REPORT_ANSWER_CHARS] + "..."
        reasoning = str(evaluation.get("reasoning") or "").strip()
        if len(reasoning) > MAX_REPORT_REASONING_CHARS:
            reasoning = reasoning[:MAX_REPORT_REASONING_CHARS] + "..."
        lines.extend(
            [
                f"[Ответ {index}]",
                f"Вопрос: {record.get('question') or ''}",
                f"Тема: {record.get('topic') or 'Без темы'}",
                f"Номер follow-up: {record.get('follow_up_idx')}",
                f"Follow-up: {'да' if record.get('is_follow_up') else 'нет'}",
                f"Ответ: {answer}",
                f"Оценка: {evaluation.get('score')}",
                f"Confidence: {evaluation.get('confidence')}",
                "Сильные стороны: "
                f"{_format_items(evaluation.get('strengths')) or 'не указаны'}",
                "Пробелы: "
                f"{_format_items(evaluation.get('gaps')) or 'не указаны'}",
                f"is_dont_know: {evaluation.get('is_dont_know')}",
                f"is_off_topic: {evaluation.get('is_off_topic')}",
                f"Reasoning: {reasoning}",
                "",
            ]
        )
    return "\n".join(lines).strip()


def _fallback_final_report(
    answers: list[dict],
    avg_score: float,
    total_answered: int,
    by_topic: dict[str, float],
    note: str,
) -> dict:
    """Собрать отчёт без LLM, если вызов модели не удался."""
    strengths: list[str] = []
    weaknesses: list[str] = []
    for record in answers:
        if not isinstance(record, dict):
            continue
        evaluation = record.get("evaluation") or {}
        for item in _string_items(evaluation.get("strengths")):
            if item not in strengths:
                strengths.append(item)
        for item in _string_items(evaluation.get("gaps")):
            if item not in weaknesses:
                weaknesses.append(item)

    recommendations = []
    if total_answered == 0:
        recommendations.append(
            "Ответьте на вопросы интервью, чтобы получить развёрнутую оценку."
        )
    else:
        recommendations.append(
            "Повторите темы с наименьшими оценками и потренируйтесь "
            "формулировать ответы."
        )

    overall = (
        "Не удалось получить текстовый отзыв LLM; "
        "числовые метрики рассчитаны автоматически."
    )
    if note:
        overall = f"{overall} {note}"
    return {
        "avg_score": avg_score,
        "total_answered": total_answered,
        "by_topic": by_topic,
        "strengths": strengths[:10],
        "weaknesses": weaknesses[:10],
        "recommendations": recommendations,
        "overall_feedback": overall,
    }


def _format_final_report_message(report: dict) -> str:
    """Сформировать текст итогового отчёта для пользователя."""
    lines = [
        "Итоговый отчёт по мок-собеседованию:",
        f"Средний балл: {report.get('avg_score', 0)}",
        f"Ответов: {report.get('total_answered', 0)}",
    ]
    by_topic = report.get("by_topic") or {}
    if by_topic:
        lines.append(
            "Средние по темам: "
            + ", ".join(f"{topic}: {score}" for topic, score in by_topic.items())
        )
    if report.get("strengths"):
        lines.append(
            "Сильные стороны: " + _format_items(report["strengths"])
        )
    if report.get("weaknesses"):
        lines.append(
            "Слабые стороны: " + _format_items(report["weaknesses"])
        )
    if report.get("recommendations"):
        lines.append(
            "Рекомендации: " + _format_items(report["recommendations"])
        )
    overall = str(report.get("overall_feedback") or "").strip()
    if overall:
        lines.append(f"Итог: {overall}")
    return "\n".join(lines)


def final_report(state: AgentState) -> dict:
    """LLM-нода: сформировать итоговый отчёт, цифры пересчитать самим."""
    logger.info("Вызвана нода: final_report")
    role, level, skills, requirement_topics = _requirements_for_questions(state)
    answers = list(state.get("interview_answers") or [])
    avg_score, total_answered, by_topic = _report_metrics(answers)
    status = str(state.get("interview_status") or INTERVIEW_STATUS_ACTIVE)
    note = _partial_report_note(status, total_answered)

    dialog = [
        {"role": "system", "content": final_report_prompt},
        {
            "role": "user",
            "content": _build_final_report_user_content(
                role,
                level,
                skills,
                requirement_topics,
                status,
                avg_score,
                total_answered,
                by_topic,
                answers,
            ),
        },
    ]
    model = state.get("models", {}).get("final_report", DEFAULT_MODEL)
    try:
        llm_result: LlmResponse = llm_call(
            dialog, structure=FinalReport, model=model
        )
    except Exception as exc:
        logger.warning(
            "final_report: LLM не сформировал отчёт: %s", exc
        )
        report = _fallback_final_report(
            answers, avg_score, total_answered, by_topic, note
        )
        message = _format_final_report_message(report)
        return _base_update(
            state,
            message,
            final_report=report,
            final_answer=message,
        )

    metrics = {
        "input_tokens": llm_result.input_tokens,
        "output_tokens": llm_result.output_tokens,
        "price": llm_result.price,
        "llm_elapsed_time": llm_result.elapsed_ms,
    }
    raw_report = llm_result.response
    if isinstance(raw_report, FinalReport):
        raw_report = raw_report.model_dump()
    if not isinstance(raw_report, dict):
        raw_report = {}

    overall_feedback = str(raw_report.get("overall_feedback") or "").strip()
    if not overall_feedback:
        overall_feedback = "Итоговый отчёт сформирован по результатам интервью."
    if note and note not in overall_feedback:
        overall_feedback = f"{overall_feedback} {note}".strip()

    report = {
        "avg_score": avg_score,
        "total_answered": total_answered,
        "by_topic": by_topic,
        "strengths": _string_items(raw_report.get("strengths")),
        "weaknesses": _string_items(raw_report.get("weaknesses")),
        "recommendations": _string_items(
            raw_report.get("recommendations")
        ),
        "overall_feedback": overall_feedback,
    }
    logger.info(
        "final_report: avg=%s, answered=%s", avg_score, total_answered
    )
    message = _format_final_report_message(report)
    return _base_update(
        state,
        message,
        final_report=report,
        final_answer=message,
        **metrics,
    )


def session_save(state: AgentState) -> dict:
    """Сохранить итоговый отчёт сессии в SQLite с датой и временем."""
    logger.info("Вызвана нода: session_save")
    session_id = str(state.get("session_id") or uuid.uuid4())
    saved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    role, level, _, _ = _requirements_for_questions(state)
    status = str(state.get("interview_status") or "")
    report = state.get("final_report") or {}
    report_json = json.dumps(report, ensure_ascii=False, default=str)

    try:
        SESSIONS_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(SESSIONS_DB_PATH)
        try:
            with connection:
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS interview_sessions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        session_id TEXT NOT NULL UNIQUE,
                        saved_at TEXT NOT NULL,
                        role TEXT,
                        level TEXT,
                        interview_status TEXT,
                        final_report TEXT NOT NULL
                    )
                    """
                )
                connection.execute(
                    """
                    INSERT INTO interview_sessions (
                        session_id, saved_at, role, level,
                        interview_status, final_report
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(session_id) DO UPDATE SET
                        saved_at=excluded.saved_at,
                        role=excluded.role,
                        level=excluded.level,
                        interview_status=excluded.interview_status,
                        final_report=excluded.final_report
                    """,
                    (
                        session_id,
                        saved_at,
                        role,
                        level,
                        status,
                        report_json,
                    ),
                )
        finally:
            connection.close()
    except (sqlite3.Error, OSError) as exc:
        logger.warning(
            "session_save: не удалось сохранить сессию: %s", exc
        )
    else:
        logger.info(
            "session_save: отчёт сессии %s сохранён в %s",
            session_id,
            SESSIONS_DB_PATH,
        )

    return _base_update(state, "", session_id=session_id)


def smalltalk(state: AgentState) -> dict:
    """Статичный дружелюбный ответ вне ветки собеседования."""
    logger.info("Вызвана нода: smalltalk")
    message = (
        "Привет! Я HR-ассистент: могу проанализировать вакансии или "
        "провести мок-собеседование."
    )
    print(f"[smalltalk] {message}")
    return _base_update(state, message, final_answer=message)
