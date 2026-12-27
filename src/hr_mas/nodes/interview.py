"""Узлы-заглушки ветки проведения мок-собеседования.

На этом этапе реализован только основной граф ветки: узлы печатают
человекочитаемые заглушки, читают ответы пользователя там, где это нужно,
и заполняют соответствующие поля ``AgentState`` данными-заглушками.
Реальные LLM-вызовы и загрузка требований/вопросов появятся позже.
"""

import logging
import uuid

from hr_mas.state import AgentState

logger = logging.getLogger(__name__)

INTERVIEW_STATUS_ACTIVE = "active"

DEFAULT_QUESTION = "Что такое GIL?"
DEFAULT_RAW_QUESTIONS = [
    "Что такое GIL?",
    "Чем list отличается от tuple?",
    "Как работает декоратор в Python?",
]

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
    """Вернуть ранжированные вопросы или собрать их из raw_questions."""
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


def questions_loader(state: AgentState) -> dict:
    """Заглушка загрузчика сырых вопросов."""
    logger.info("Вызвана нода: questions_loader")
    raw_questions = list(DEFAULT_RAW_QUESTIONS)
    print(f"[questions_loader] вопросы: {raw_questions}")
    return _base_update(
        state,
        f"[stub] raw_questions: {raw_questions}",
        raw_questions=raw_questions,
    )


def questions_planner(state: AgentState) -> dict:
    """Заглушка планировщика: план собеседования и ранжированные вопросы."""
    logger.info("Вызвана нода: questions_planner")
    raw_questions = state.get("raw_questions") or DEFAULT_RAW_QUESTIONS
    interview_plan = {
        "role_type": "technical",
        "difficulty": "middle",
        "question_categories": ["Python core", "ООП", "Базы данных"],
        "estimated_duration_min": 15,
        "rationale": "Заглушка плана мок-собеседования.",
    }
    ranked_questions = [
        {
            "text": str(question),
            "topic": "python",
            "difficulty": "middle",
            "source": "vacancy_skills",
        }
        for question in raw_questions
    ]
    print(f"[questions_planner] план: {interview_plan}")
    return _base_update(
        state,
        f"[stub] interview_plan: {interview_plan}",
        interview_plan=interview_plan,
        ranked_questions=ranked_questions,
        current_question_idx=0,
        current_follow_up_idx=0,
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
