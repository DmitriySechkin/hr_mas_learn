"""FastAPI-приложение для графа HR-агента.

Основной сценарий демонстрации — мок-собеседование через HTTP:

* ``POST /interviews`` запускает новую сессию и возвращает первый вопрос;
* ``POST /interviews/{thread_id}/answers`` передаёт ответ и возвращает
  следующий вопрос или итоговый отчёт;
* ``POST /interviews/{thread_id}/resume`` продолжает сессию, прерванную
  внутри узла (без созданного interrupt);
* ``GET /interviews/{thread_id}`` показывает сохранённое состояние без
  продолжения графа.

Сессия идентифицируется ``thread_id``. Благодаря checkpointer состояние
хранится в ``data/sessions.db`` и переживает перезапуск приложения.
"""

import logging
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from langgraph.types import Command
from pydantic import BaseModel, Field

from hr_mas.checkpoint import open_checkpointer
from hr_mas.graph import build_graph
from hr_mas.interaction import interrupt_question
from hr_mas.runtime import AppRuntime
from hr_mas.storage import SESSIONS_DB_PATH

logger = logging.getLogger(__name__)

Lifespan = Callable[[FastAPI], AbstractAsyncContextManager[None]]

INTERVIEW_MODEL_KEYS = (
    "router",
    "vacancy_agent",
    "reviewer",
    "requirements_agent",
    "requirements_finalize",
    "questions_loader",
    "questions_planner",
    "answer_evaluator",
    "final_report",
)

EXAMPLE_QUERY = (
    "Проведи мок собеседование на позицию Python-разработчик, "
    "уровень middle"
)


@asynccontextmanager
async def app_lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Поднять MCP-runtime, checkpointer и граф на время жизни приложения."""
    logger.info("FastAPI: запуск MCP runtime и checkpointer")
    app_runtime = AppRuntime()
    await app_runtime.start()
    application.state.runtime = app_runtime
    try:
        async with open_checkpointer() as checkpointer:
            application.state.checkpointer = checkpointer
            application.state.graph = build_graph(app_runtime, checkpointer)
            logger.info(
                "FastAPI: граф готов, MCP-инструментов: %d",
                len(app_runtime.openai_tools),
            )
            yield
    finally:
        await app_runtime.aclose()
        app_runtime.stop()
        application.state.runtime = None
        logger.info("FastAPI: runtime остановлен")


class InterviewStartRequest(BaseModel):
    """Запрос на запуск новой сессии."""

    query: str = Field(
        ...,
        min_length=1,
        description="Запрос пользователя, например про мок-собеседование",
    )
    thread_id: str | None = Field(
        None,
        description=(
            "Идентификатор потока. Если не передан, будет сгенерирован. "
            "Для нового интервью нужен новый thread_id"
        ),
    )
    model: str | None = Field(
        None,
        description=(
            "Одна модель для всех LLM-узлов. Используется, если "
            "per-node словарь models не передан"
        ),
    )
    models: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Модели по узлам графа. Пустой словарь — использовать "
            "model (если задан) или модели по умолчанию из конфигурации"
        ),
    )
    hitl_number: int = Field(
        3,
        ge=0,
        description="Сколько уточнений HITL разрешить до перехода к ветке",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "query": EXAMPLE_QUERY,
                    "model": "openai/gpt-4o-mini",
                    "hitl_number": 3,
                }
            ]
        }
    }


class InterviewAnswerRequest(BaseModel):
    """Ответ кандидата на текущий вопрос интервью."""

    answer: str = Field(..., description="Текст ответа пользователя")


class InterviewStateResponse(BaseModel):
    """Состояние сессии: вопрос, на котором она стоит, или итог."""

    thread_id: str
    status: Literal["waiting_for_answer", "incomplete", "completed"]
    next_nodes: list[str] = Field(
        default_factory=list,
        description="Узлы, которые граф выполнит следующими",
    )
    question: dict[str, Any] | None = Field(
        None,
        description="Payload interrupt: вопрос и его метаданные",
    )
    question_text: str | None = Field(
        None,
        description="Текст текущего вопроса для показа пользователю",
    )
    interview_status: str | None = None
    current_question_idx: int | None = None
    current_follow_up_idx: int | None = None
    questions_total: int | None = None
    answers: list[dict[str, Any]] = Field(default_factory=list)
    final_answer: str | None = None
    final_report: dict[str, Any] | None = None


class HealthResponse(BaseModel):
    """Проверка готовности приложения."""

    status: str = "ok"
    graph_ready: bool
    mcp_tools: int
    sessions_db: str


def make_initial_state(
    query: str,
    models: dict[str, str] | None = None,
    hitl_number: int = 3,
) -> dict[str, Any]:
    """Собрать начальное состояние графа для новой сессии."""
    return {
        "user_input": query,
        "messages": [],
        "need_clarification": False,
        "clarification_question": "",
        "query_type": None,
        "hitl_number": hitl_number,
        "input_tokens": 0,
        "output_tokens": 0,
        "price": 0.0,
        "llm_elapsed_time": 0,
        "final_answer": "",
        "analityc_iterations": 0,
        "tool_trace": [],
        "models": dict(models or {}),
        "acl_history_review": [],
        "review_round": 0,
        "review_verdict": "",
        "force_final_answer": False,
        "final_answer_forced": False,
        "completion_status": "",
        "interview_status": "active",
        "current_question_idx": 0,
        "current_follow_up_idx": 0,
        "interview_answers": [],
        "interview_plan": {},
        "final_report": {},
    }


def _thread_config(thread_id: str) -> dict[str, dict[str, str]]:
    return {"configurable": {"thread_id": thread_id}}


def _graph(request: Request) -> Any:
    graph = getattr(request.app.state, "graph", None)
    if graph is None:
        raise HTTPException(
            status_code=503,
            detail="Граф ещё не инициализирован",
        )
    return graph


def _interrupt_payload(snapshot: Any) -> dict[str, Any] | None:
    """Нормализовать payload первого interrupt в словарь."""
    interrupts = getattr(snapshot, "interrupts", ())
    if not interrupts:
        return None
    value = interrupts[0].value
    if isinstance(value, dict):
        return value
    return {"type": "text", "question": str(value)}


def _has_state(snapshot: Any) -> bool:
    return bool(
        getattr(snapshot, "values", None)
        or getattr(snapshot, "interrupts", None)
        or getattr(snapshot, "next", None)
    )


def _state_response(thread_id: str, snapshot: Any) -> InterviewStateResponse:
    values = snapshot.values or {}
    question = _interrupt_payload(snapshot)
    next_nodes = list(getattr(snapshot, "next", ()) or ())
    plan = values.get("interview_plan") or {}
    questions_total = (
        plan.get("total_questions") if isinstance(plan, dict) else None
    )
    answers = values.get("interview_answers") or []
    if not isinstance(answers, list):
        answers = []

    if question is not None:
        status = "waiting_for_answer"
    elif next_nodes:
        # Граф был прерван извне (например, Cancel во время шага LLM):
        # checkpoint сохранился, но interrupt ещё не создан.
        status = "incomplete"
    else:
        status = "completed"

    return InterviewStateResponse(
        thread_id=thread_id,
        status=status,
        next_nodes=next_nodes,
        question=question,
        question_text=(
            interrupt_question(question) if question is not None else None
        ),
        interview_status=values.get("interview_status"),
        current_question_idx=values.get("current_question_idx"),
        current_follow_up_idx=values.get("current_follow_up_idx"),
        questions_total=questions_total,
        answers=answers,
        final_answer=values.get("final_answer") or None,
        final_report=values.get("final_report") or None,
    )


def create_app(lifespan_fn: Lifespan | None = None) -> FastAPI:
    """Создать FastAPI-приложение (фабрика удобна для тестов)."""
    application = FastAPI(
        title="HR MAS API",
        description=(
            "HTTP-обёртка над мультиагентным HR-графом. "
            "Демонстрационный сценарий — мок-собеседование через "
            "`POST /interviews` и `POST /interviews/{thread_id}/answers`."
        ),
        version="0.1.0",
        lifespan=lifespan_fn or app_lifespan,
    )

    @application.get("/health", response_model=HealthResponse, tags=["system"])
    async def health(request: Request) -> HealthResponse:
        app_runtime = getattr(request.app.state, "runtime", None)
        return HealthResponse(
            graph_ready=getattr(request.app.state, "graph", None) is not None,
            mcp_tools=(
                len(app_runtime.openai_tools) if app_runtime is not None else 0
            ),
            sessions_db=str(SESSIONS_DB_PATH),
        )

    @application.post(
        "/interviews",
        response_model=InterviewStateResponse,
        status_code=201,
        tags=["interview"],
        summary="Начать новое интервью",
    )
    async def start_interview(
        payload: InterviewStartRequest,
        request: Request,
    ) -> InterviewStateResponse:
        graph = _graph(request)
        thread_id = (payload.thread_id or "").strip() or uuid.uuid4().hex
        config = _thread_config(thread_id)
        snapshot = await graph.aget_state(config)
        if _has_state(snapshot):
            raise HTTPException(
                status_code=409,
                detail=(
                    "Поток с таким thread_id уже существует. "
                    "Для нового интервью используйте новый thread_id, "
                    "а для продолжения — POST /interviews/"
                    f"{thread_id}/answers (если граф ждёт ответ) или "
                    f"POST /interviews/{thread_id}/resume (если шаг прерван)."
                ),
            )

        models = dict(payload.models)
        if not models and payload.model:
            models = {key: payload.model for key in INTERVIEW_MODEL_KEYS}

        initial_state = make_initial_state(
            payload.query,
            models,
            payload.hitl_number,
        )
        try:
            await graph.ainvoke(initial_state, config)
        except Exception as exc:  # pragma: no cover - защита HTTP-слоя
            # thread_id мог быть сгенерирован сервером: без него клиент не
            # сможет найти сохранённый checkpoint и продолжить сессию.
            logger.exception(
                "Ошибка запуска интервью (thread_id=%s)", thread_id
            )
            raise HTTPException(
                status_code=500,
                detail=(
                    f"Ошибка запуска графа (thread_id={thread_id}): {exc}"
                ),
                headers={"X-Thread-ID": thread_id},
            ) from exc

        snapshot = await graph.aget_state(config)
        return _state_response(thread_id, snapshot)

    @application.post(
        "/interviews/{thread_id}/answers",
        response_model=InterviewStateResponse,
        tags=["interview"],
        summary="Ответить на текущий вопрос",
    )
    async def answer_interview(
        thread_id: str,
        payload: InterviewAnswerRequest,
        request: Request,
    ) -> InterviewStateResponse:
        graph = _graph(request)
        config = _thread_config(thread_id)
        snapshot = await graph.aget_state(config)

        if not _has_state(snapshot):
            raise HTTPException(
                status_code=404,
                detail="Сессия не найдена",
            )
        if not getattr(snapshot, "interrupts", None):
            raise HTTPException(
                status_code=409,
                detail=(
                    "Сессия не ожидает ответа: она завершена или была "
                    "прервана. Для прерванной сессии вызовите "
                    f"POST /interviews/{thread_id}/resume."
                ),
            )

        try:
            await graph.ainvoke(Command(resume=payload.answer), config)
        except Exception as exc:  # pragma: no cover - защита HTTP-слоя
            logger.exception("Ошибка продолжения интервью")
            raise HTTPException(
                status_code=500,
                detail=f"Ошибка продолжения графа: {exc}",
            ) from exc

        snapshot = await graph.aget_state(config)
        return _state_response(thread_id, snapshot)

    @application.get(
        "/interviews/{thread_id}",
        response_model=InterviewStateResponse,
        tags=["interview"],
        summary="Состояние сессии",
    )
    async def get_interview(
        thread_id: str,
        request: Request,
    ) -> InterviewStateResponse:
        graph = _graph(request)
        snapshot = await graph.aget_state(_thread_config(thread_id))
        if not _has_state(snapshot):
            raise HTTPException(
                status_code=404,
                detail="Сессия не найдена",
            )
        return _state_response(thread_id, snapshot)

    @application.post(
        "/interviews/{thread_id}/resume",
        response_model=InterviewStateResponse,
        tags=["interview"],
        summary="Продолжить прерванную сессию",
    )
    async def resume_interview(
        thread_id: str,
        request: Request,
    ) -> InterviewStateResponse:
        graph = _graph(request)
        config = _thread_config(thread_id)
        snapshot = await graph.aget_state(config)
        if not _has_state(snapshot):
            raise HTTPException(
                status_code=404,
                detail="Сессия не найдена",
            )
        if getattr(snapshot, "interrupts", None):
            raise HTTPException(
                status_code=409,
                detail=(
                    "Сессия уже ожидает ответа; используйте "
                    f"POST /interviews/{thread_id}/answers."
                ),
            )
        if not getattr(snapshot, "next", None):
            raise HTTPException(
                status_code=409,
                detail="Сессия уже завершена",
            )

        try:
            await graph.ainvoke(None, config)
        except Exception as exc:  # pragma: no cover - защита HTTP-слоя
            logger.exception("Ошибка возобновления интервью")
            raise HTTPException(
                status_code=500,
                detail=f"Ошибка возобновления графа: {exc}",
            ) from exc

        snapshot = await graph.aget_state(config)
        return _state_response(thread_id, snapshot)

    @application.delete(
        "/interviews/{thread_id}",
        tags=["interview"],
        summary="Удалить сессию из checkpointer",
    )
    async def delete_interview(
        thread_id: str,
        request: Request,
    ) -> dict[str, str]:
        checkpointer = getattr(request.app.state, "checkpointer", None)
        if checkpointer is None:
            raise HTTPException(
                status_code=503,
                detail="Checkpointer ещё не инициализирован",
            )
        await checkpointer.adelete_thread(thread_id)
        return {"deleted": thread_id}

    return application


app = create_app()
