"""Pydantic-модели домена HR-ассистента и типы маршрутизации."""

from enum import Enum
from typing import Annotated, Literal, Optional

from pydantic import BaseModel, Field


class Vacancy(BaseModel):
    """Вакансия в нормализованном виде."""

    id: str
    title: str
    company: Optional[str] = None
    region: Optional[str] = None
    salary_min: Optional[int] = None
    salary_max: Optional[int] = None
    experience: Optional[str] = None
    description: Optional[str] = None
    url: Optional[str] = None


class VacancyFilter(BaseModel):
    """Фильтр поиска вакансий."""

    text: Optional[str] = None
    region: Optional[str] = None
    experience_from: Optional[int] = None
    experience_to: Optional[int] = None
    limit: int = Field(default=20, le=100)


class SalaryStats(BaseModel):
    """Статистика зарплат по выборке."""

    sample_size: int
    salary_median: Optional[int] = None
    salary_min: Optional[int] = None
    salary_max: Optional[int] = None
    by_experience: dict[str, dict] = {}


class VacancyReport(BaseModel):
    """Structured output Vacancy Analyst."""

    query: str
    filters: VacancyFilter
    total_found: int
    sample_size: int
    salary_stats: Optional[SalaryStats] = None
    skill_frequency: dict[str, int] = {}
    region_breakdown: dict[str, int] = {}
    citations: list[str] = []
    answer: str


class UserProfile(BaseModel):
    """Профиль пользователя для подбора вакансий и собеседований."""

    user_id: str
    skills: list[str] = []
    experience_years: Optional[float] = None
    target_role: Optional[str] = None
    target_region: Optional[str] = None


class InterviewPlan(BaseModel):
    """План мок-собеседования."""

    role_type: Literal["technical", "operational", "service", "managerial"]
    difficulty: Literal["junior", "middle", "senior"]
    question_categories: list[str]
    estimated_duration_min: int = 15
    rationale: str


class Requirements(BaseModel):
    """Требования для мок-собеседования, собранные по диалогу и вакансиям."""

    role: str
    level: Literal["junior", "middle", "senior"]
    total_questions: int = 7
    skills: list[str] = []
    topics: list[str] = []


class QuestionSelection(BaseModel):
    """Выбор наиболее релевантных результатов веб-поиска для вопросов."""

    selected_indices: list[int] = Field(
        default_factory=list,
        description="Номера выбранных результатов поиска (нумерация с 1).",
    )


class QuestionTopic(BaseModel):
    """Тема мок-собеседования и вопросы по ней."""

    topic: str = Field(description="Название темы.")
    questions: list[str] = Field(
        default_factory=list,
        description="Вопросы по этой теме.",
    )


class QuestionsPlan(BaseModel):
    """Пул вопросов мок-собеседования, разбитый по темам."""

    topics: list[QuestionTopic] = Field(
        default_factory=list,
        description="Темы с вопросами.",
    )


class Question(BaseModel):
    """Вопрос мок-собеседования."""

    text: str
    topic: str
    difficulty: str
    source: Literal["vacancy_skills", "situational", "weak_topic"]


class AnswerEvaluation(BaseModel):
    """Оценка ответа кандидата."""

    score: int = Field(
        ge=0,
        le=5,
        description="Оценка ответа по шкале от 0 до 5.",
    )
    confidence: Literal["high", "medium", "low"] = "low"
    is_dont_know: bool = False
    is_off_topic: bool = False
    needs_follow_up: bool = False
    needs_hint: bool = False
    follow_up_question: str = ""
    strengths: list[str] = []
    gaps: list[str] = []
    reasoning: str = ""


class FinalReport(BaseModel):
    """Текстовые поля итогового отчёта.

    Числовые метрики (avg_score, total_answered, by_topic) считает код:
    LLM возвращает только текст, чтобы не зависеть от производителя модели
    и его ограничений на JSON Schema.
    """

    strengths: list[str] = Field(
        description="Сильные стороны кандидата по ответам."
    )
    weaknesses: list[str] = Field(
        description="Слабые стороны и пробелы в знаниях."
    )
    recommendations: list[str] = Field(
        description="Конкретные рекомендации по итогам интервью."
    )
    overall_feedback: str = Field(
        description="Итоговый текстовый отзыв по интервью."
    )


class ReviewFormat(BaseModel):
    """Structured output ревьюера: вердикт и замечания к ответу аналитика."""

    verdict: Literal["approve", "revise"]
    issues: list[str] = Field(
        default_factory=list,
        description="Конкретные замечания по полноте или техническим деталям.",
    )
    suggestions: list[str] = Field(
        default_factory=list,
        description="Что именно исправить в ответе (пусто при approve).",
    )


class RouterType(str, Enum):
    """Тип запроса, определённый роутером."""

    analys = "analys"
    interview = "interview"
    resume_assyst = "resume_assyst"
    hitl = "hitl"


class RouterFormat(BaseModel):
    """Structured output роутера."""

    query_type: RouterType
    need_clarification: Annotated[bool, Field(description="")]
    clarification_question: Annotated[str, Field(description="")]
