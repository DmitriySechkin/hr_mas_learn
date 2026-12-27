"""Узлы ветки проведения мок-собеседования.

``questions_loader`` находит материалы через Tavily, отбирает 5 наиболее
релевантных результатов с помощью LLM и извлекает их детальный контент.
Остальные узлы пока остаются заглушками: печатают человекочитаемые
сообщения, читают ответы пользователя там, где это нужно, и заполняют
соответствующие поля ``AgentState`` данными-заглушками.
"""

import json
import logging
import uuid

from hr_mas.config import DEFAULT_MODEL
from hr_mas.llm import LlmResponse, llm_call
from hr_mas.prompts import (
    questions_loader_select_prompt,
    questions_planner_prompt,
)
from hr_mas.schemas import QuestionSelection, QuestionsPlan, QuestionTopic
from hr_mas.state import AgentState

logger = logging.getLogger(__name__)

INTERVIEW_STATUS_ACTIVE = "active"

DEFAULT_QUESTION = "Что такое GIL?"
DEFAULT_RAW_QUESTIONS = [
    "Что такое GIL?",
    "Чем list отличается от tuple?",
    "Как работает декоратор в Python?",
]

QUESTIONS_SEARCH_LIMIT = 15
QUESTIONS_SELECT_LIMIT = 5
MAX_SELECTION_SNIPPET_CHARS = 2000
DEFAULT_TOTAL_QUESTIONS = 7
MAX_PLANNER_DOCUMENT_CHARS = 6000
LLM_KNOWLEDGE_NOTE = (
    "Вопросы сформированы на основе собственных знаний LLM, "
    "без актуальных обновлений."
)

COACH_ACTIONS = ("follow_up", "next", "skip_topic", "pause", "complete")


def _read_input(default: str) -> str:
    """Прочитать ответ пользователя; вне интерактива вернуть заглушку."""
    try:
        return input("> ")
    except (EOFError, OSError):
        # Запуск без доступного stdin (например, из автотеста или конвейера):
        # граф всё равно должен пройти ветку до конца.
        return default


def _base_update(state: AgentState, content: str, **updates) -> dict:
    """Добавить assistant-сообщение и вернуть общий для ветки статус."""
    new_messages = (
        [{"role": "assistant", "content": content}] if content else []
    )
    return {
        "messages": new_messages,
        "interview_status": INTERVIEW_STATUS_ACTIVE,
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

    raw = state.get("raw_questions") or DEFAULT_RAW_QUESTIONS
    return [
        {
            "text": str(question),
            "topic": "python",
            "difficulty": "middle",
            "source": "vacancy_skills",
        }
        for question in raw
    ]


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
    return {
        "role": role,
        "level": level,
        "topics": [group["topic"] for group in topics_out],
        "total_questions": sum(
            len(group["questions"]) for group in topics_out
        ),
        "questions_source": source,
        "freshness_note": freshness_note,
    }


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
        empty_plan = _planner_plan(
            role, level, [], source, freshness_note
        )
        return _base_update(
            state,
            freshness_note,
            interview_plan=empty_plan,
            questions_by_topic=[],
            ranked_questions=[],
            raw_questions=[],
            current_question_idx=0,
            current_follow_up_idx=0,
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
    elif actual_total < requested_total:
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


def interviewer(state: AgentState) -> dict:
    """Заглушка интервьюера: задать текущий вопрос и сохранить ответ."""
    logger.info("Вызвана нода: interviewer")
    questions = _ranked_questions(state)
    question_idx = int(state.get("current_question_idx") or 0)
    follow_up_idx = int(state.get("current_follow_up_idx") or 0)

    if 0 <= question_idx < len(questions):
        question = str(questions[question_idx].get("text") or DEFAULT_QUESTION)
    else:
        question = DEFAULT_QUESTION

    if follow_up_idx:
        question = f"Уточнение по вопросу: {question}"

    print(f"[interviewer] {question}")
    answer = _read_input("Заглушка ответа")

    answers = list(state.get("interview_answers") or [])
    answers.append(answer)

    return _with_user_message(
        state,
        question,
        answer,
        last_answer=answer,
        interview_answers=answers,
    )


def answer_evaluator(state: AgentState) -> dict:
    """Заглушка оценки ответа кандидата."""
    logger.info("Вызвана нода: answer_evaluator")
    last_evaluation = {
        "score": 3,
        "strengths": ["Ответ по существу"],
        "gaps": ["Не хватает деталей"],
        "recommendation": "complete",
        "reference_criteria": ["Определение GIL", "Влияние на многопоточность"],
    }
    print(f"[answer_evaluator] оценка: {last_evaluation}")
    return _base_update(
        state,
        f"[stub] last_evaluation: {last_evaluation}",
        last_evaluation=last_evaluation,
    )


def coach(state: AgentState) -> dict:
    """Заглушка коуча: выбрать следующее действие ветки."""
    logger.info("Вызвана нода: coach")
    evaluation = state.get("last_evaluation") or {}
    recommendation = str(evaluation.get("recommendation") or "").strip().lower()
    action = recommendation if recommendation in COACH_ACTIONS else "next"

    questions = _ranked_questions(state)
    question_idx = int(state.get("current_question_idx") or 0)

    # Если вопросов больше нет, «next» и «skip_topic» завершают собеседование.
    if action in ("next", "skip_topic") and question_idx + 1 >= len(questions):
        action = "complete"

    updates: dict = {"coach_action": action}
    if action == "next":
        updates["current_question_idx"] = question_idx + 1
        updates["current_follow_up_idx"] = 0
    elif action == "skip_topic":
        updates["current_question_idx"] = question_idx + 1
        updates["current_follow_up_idx"] = 0
    elif action == "follow_up":
        updates["current_follow_up_idx"] = (
            int(state.get("current_follow_up_idx") or 0) + 1
        )

    print(f"[coach] действие: {action}")
    return _base_update(state, f"[stub] coach: {action}", **updates)


def final_report(state: AgentState) -> dict:
    """Заглушка финального отчёта по собеседованию."""
    logger.info("Вызвана нода: final_report")
    evaluation = state.get("last_evaluation") or {}
    final_report = {
        "summary": "Заглушка итогового отчёта по мок-собеседованию.",
        "questions_total": len(_ranked_questions(state)),
        "questions_answered": len(state.get("interview_answers") or []),
        "last_score": evaluation.get("score"),
        "recommendation": evaluation.get("recommendation"),
    }
    print(f"[final_report] отчёт: {final_report}")
    return _base_update(
        state,
        f"[stub] final_report: {final_report}",
        final_report=final_report,
    )


def session_save(state: AgentState) -> dict:
    """Заглушка сохранения сессии собеседования."""
    logger.info("Вызвана нода: session_save")
    session_id = state.get("session_id") or str(uuid.uuid4())
    print(f"[session_save] сессия {session_id} сохранена (заглушка)")
    return _base_update(
        state,
        f"[stub] session_save: {session_id}",
        session_id=session_id,
    )


def smalltalk(state: AgentState) -> dict:
    """Заглушка smalltalk: дружелюбный ответ вне ветки собеседования."""
    logger.info("Вызвана нода: smalltalk")
    message = (
        "Привет! Я HR-ассистент: могу проанализировать вакансии или "
        "провести мок-собеседование."
    )
    print(f"[smalltalk] {message}")
    return _base_update(state, message)
