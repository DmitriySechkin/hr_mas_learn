# HR MAS — мультиагентный HR-ассистент

## О проекте

HR-ассистент на LangGraph: роутер определяет интент запроса, HITL-нода уточняет
формулировку, vacancy-агент отвечает по рынку труда через MCP-инструменты
SuperJob (поиск вакансий, статистика зарплат/городов/опыта, справочник отраслей),
а финальный ответ проверяет reviewer.

Отдельная ветка проводит **мок-собеседование**: собирает требования по вакансиям,
готовит пул вопросов (при наличии ключа Tavily — с опорой на веб-материалы),
задаёт вопросы через `interrupt()`, оценивает каждый ответ, добавляет до двух
уточняющих вопросов к основному, формирует итоговый отчёт и сохраняет его в
SQLite. Полезен HR-специалисту и рекрутеру — быстро оценить зарплаты и спрос по
региону и отрасли, — и соискателю: проверить ожидания, сравнить вакансии и
потренироваться на мок-собеседовании перед откликом.


## Скринкаст

> TODO: вставить ссылку на запись демонстрации (Яндекс Диск / Google Диск,
> доступ по ссылке без запроса доступа). Видео в репозиторий не кладётся.

## Как запустить

### Требования

| Что | Значение |
| --- | --- |
| Python | **3.14** (проверено на 3.14.7; используются `X \| None`, `list[str]`, `Path`) |
| Пакетный менеджер | **uv** — зависимости зафиксированы в `uv.lock` |
| LLM | OpenAI-совместимый endpoint, ключ `OPENAI_API_KEY` |
| Данные | ключ SuperJob `SUPERJOB_SECRET_KEY` ([api.superjob.ru](https://api.superjob.ru)); для вопросов собеседования — ключ Tavily `TAVILY_KEY_NEW` |
| ОС | Windows / Linux / macOS |

`pyproject.toml` не содержит `requires-python`: фактическая версия — 3.14.

### Установка (uv)

```bash
# 1. поставить uv, если его нет
pip install uv
# Linux/macOS: curl -LsSf https://astral.sh/uv/install.sh | sh
# Windows:     powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

# 2. Python 3.14 (если в системе нет)
uv python install 3.14

# 3. создать .venv и поставить зависимости из uv.lock
uv sync

# 4. заполнить ключи
cp .env.example .env      # Linux/macOS
copy .env.example .env    # Windows
```

`uv run` сам подхватывает `.venv`, активировать окружение вручную не обязательно.

### Переменные окружения (`.env`)

| Переменная | Обязательна | По умолчанию |
| --- | --- | --- |
| `OPENAI_API_KEY` | да | — |
| `OPENAI_BASE_URL` | нет | `https://litellm.standard-data.ru/v1` |
| `SUPERJOB_SECRET_KEY` | да | — |
| `TAVILY_KEY_NEW` | да для веб-поиска (`web_search` / `web_extract`, в т.ч. подбор вопросов для мок-собеседования) | — |
| `DEFAULT_MODEL` | нет | `gpt-5.1` |
| `LLM_TIMEOUT_SEC` | нет | `1800` |
| `LLM_CONNECT_TIMEOUT_SEC` | нет | `60` |
| `MCP_SERVER_HOST` | нет | `0.0.0.0` |
| `MCP_SERVER_PORT` | нет | `8801` |

Секретов в коде нет: ключи читаются только из окружения. Если `DEFAULT_MODEL` не
задан, `src/hr_mas/config.py` проверяет историческое имя `DEFUALT_MODEL_NAME` и
только затем берёт `gpt-5.1`.

### Сеть и VPN

- **Tavily работает только при включённом VPN.** Без него `web_search` /
  `web_extract` завершаются ошибкой; ветка мок-собеседования это переживает:
  `questions_loader` вернёт пустой список документов, а `questions_planner`
  построит вопросы по требованиям или собственным знаниям LLM.
- **GigaChat под VPN работает плохо** — возможны долгие ответы, ошибки и
  таймауты. Если LLM настроена на GigaChat и одновременно нужен Tavily,
  заложите время на проверку сочетания; для стабильного мок-собеседования
  с веб-поиском предпочтителен рабочий OpenAI-совместимый endpoint.

### Команды

Демо — поднимает MCP-сервер в отдельном процессе, собирает граф, задаёт запрос:

```bash
uv run python -m scripts.run_demo
# либо: uv run python scripts/run_demo.py
```

FastAPI-приложение (Swagger UI — `/docs`):

```bash
uv run python -m scripts.run_api
# http://127.0.0.1:8000/docs
```

Метрики (по умолчанию все `MODEL_CONFIGS`, 10 задач на конфигурацию):

```bash
uv run python -m scripts.run_metrics
uv run python -m scripts.run_metrics --configs 1 --concurrency 1   # быстрый прогон
```

Результаты: `data/metrics_report.json`, `data/metrics_experiments.csv`,
`data/metrics_summary.csv`, `data/metrics_by_category.csv`. Сводка и разбивка
по категориям попадают в лог (stderr).

Тесты (офлайн, без сети и LLM — вызовы подменены):

```bash
uv run python -m unittest discover -s tests -v
```

Ноутбук `notebooks/demo.ipynb` — те же шаги через импорты `hr_mas`, плюс
сохранение прогона в `data/runs/<дата_время>/` (раздел 6) и загрузка сохранённого
прогона в pandas без повторного запуска (раздел 8).

Ноутбук `notebooks/demo_interview.ipynb` запускает FastAPI-приложение в фоновом
потоке, печатает адрес Swagger UI, показывает схему скомпилированного графа и
проходит тестовый мок-собеседование через HTTP-эндпоинты. Это основной ручной
сценарий проверки алгоритма целиком;
пошаговая инструкция — в разделе
«[Проверка алгоритма в ноутбуке demo_interview](#проверка-алгоритма-в-ноутбуке-demo_interview)».

MCP-сервер можно поднять отдельно:

```bash
uv run python -m mcp_server.server
```

(streamable-http на `MCP_SERVER_PORT`, эндпоинт `/mcp`).

## Архитектура

### Агенты и узлы

Общие и аналитические узлы:

| Узел | Роль | Модель | Файл |
| --- | --- | --- | --- |
| `router` | классифицирует интент (`analys` / `interview` / `resume_assyst` / `hitl`) и решает, нужно ли уточнение | `models["router"]` | `src/hr_mas/nodes/router.py` |
| `hitl_feedback` | приостанавливает граф с уточняющим вопросом через `interrupt` | без LLM | `src/hr_mas/nodes/hitl.py` |
| `vacancy_agent` | HR-аналитик: вызывает MCP-инструменты SuperJob и пишет ответ | `models["vacancy_agent"]` | `src/hr_mas/nodes/vacancy_agent.py` |
| `vacancy_tools` | исполняет `tool_calls` через MCP-клиент | без LLM | `src/hr_mas/nodes/vacancy_tools.py` |
| `reviewer` | критик: проверяет полноту и отсутствие технических деталей, выносит `agree` / `refuse` | `models["reviewer"]` | `src/hr_mas/nodes/reviewer.py` |

Узлы ветки мок-собеседования:

| Узел | Роль | Модель | Файл |
| --- | --- | --- | --- |
| `requirements_agent` | ReAct-агент: сам решает, какие вакансии и детали запросить для сбора требований | `models["requirements_agent"]` | `src/hr_mas/nodes/requirements.py` |
| `requirements_tools` | исполняет `tool_calls` (только `search_vacancies` / `get_vacancy_details`) через MCP | без LLM | `src/hr_mas/nodes/requirements.py` |
| `requirements_finalize` | превращает диалог и результаты инструментов в `Requirements` | `models["requirements_finalize"]` | `src/hr_mas/nodes/requirements.py` |
| `questions_loader` | ищет материалы Tavily, отбирает до 5 результатов и извлекает их контент | `models["questions_loader"]` | `src/hr_mas/nodes/interview.py` |
| `questions_planner` | строит пул вопросов по темам с учётом требований и веб-материалов | `models["questions_planner"]` | `src/hr_mas/nodes/interview.py` |
| `interviewer_prepare` | выбирает текущий вопрос (или follow-up) и сохраняет его в состоянии до `interrupt()` | без LLM | `src/hr_mas/nodes/interview.py` |
| `interviewer` | HITL-нода: приостанавливает граф на вопросе и принимает ответ через `Command(resume=...)` | без LLM | `src/hr_mas/nodes/interview.py` |
| `answer_evaluator` | оценивает ответ по шкале 0–5 и решает, нужен ли follow-up | `models["answer_evaluator"]` | `src/hr_mas/nodes/interview.py` |
| `coach` | выбирает follow-up, следующий вопрос или завершение | без LLM | `src/hr_mas/nodes/interview.py` |
| `final_report` | формирует итоговый отчёт; числовые метрики пересчитывает код | `models["final_report"]` | `src/hr_mas/nodes/interview.py` |
| `session_save` | сохраняет отчёт в таблицу `interview_sessions` SQLite | без LLM | `src/hr_mas/nodes/interview.py` |
| `smalltalk` | статичный ответ на запрос вне тематик (`query_type=hitl`) | без LLM | `src/hr_mas/nodes/interview.py` |

Для LLM-узлов модель берётся из `state["models"][ключ]`, иначе используется
`DEFAULT_MODEL`. Ветка аналитики использует связку `router` → `vacancy_agent` ↔
`vacancy_tools` → `reviewer`; ветка собеседования проходит через
`requirements_agent` / `requirements_finalize`, `questions_loader`,
`questions_planner`, HITL-цикл `interviewer_prepare` → `interviewer` →
`answer_evaluator` → `coach` и завершается узлами `final_report` →
`session_save`. `smalltalk` завершает граф отдельно, без интервью и аналитики.

### Архитектурные паттерны

| Паттерн | Где | Как работает |
| --- | --- | --- |
| **Router** (диспетчеризация по интенту) | `src/hr_mas/graph.py` — условное ребро после `router` | `router` возвращает `query_type` и `need_clarification`; `route_by_intent` выбирает `hitl_feedback`, `requirements_agent`, `smalltalk` или `vacancy_agent` |
| **Tool-calling agent** (цикл «решение → tool → наблюдение») | `vacancy_agent` ↔ `vacancy_tools`; `requirements_agent` ↔ `requirements_tools` | LLM сама выбирает инструменты; результат возвращается в диалог как `role="tool"`. Лимиты: `MAX_ANALITYC_ITERATIONS = 10` для аналитики и `MAX_REQUIREMENTS_ITERATIONS = 5` для сбора требований |
| **Generator–Critic** (Reflexion: генерация → критика → доработка) | `vacancy_agent` → `reviewer` → `vacancy_agent` | `reviewer` выносит вердикт; при `refuse` агент переписывает ответ, `MAX_REVIEW_ROUNDS = 2` — одна попытка ревизии |
| **Human-in-the-loop** | `hitl_feedback`, `interviewer` | ноды вызывают `interrupt()`; пауза сохраняется в checkpointer, продолжение — `Command(resume=...)`; `run_interactive` — цикл для CLI/ноутбука |
| **Каскадный выбор источника вопросов** | `questions_loader` → `questions_planner` | источник по приоритету: веб-материалы → требования → собственные знания LLM; при сбоях ветка деградирует, а не падает |
| **Evaluate-and-route** | `answer_evaluator` → `coach` → `interviewer_prepare` / `final_report` | оценка ответа определяет follow-up, переход к следующему вопросу или завершение; максимум два follow-up на основной вопрос |

### Протокол обмена (FIPA-ACL, `protocol=review`)

В ветке аналитики взаимодействие `vacancy_agent` и `reviewer` идёт не через
общий `messages`, а через отдельную историю `acl_history_review` — это протокол
`review` на сообщениях FIPA-ACL. Ветка мок-собеседования этот протокол не
использует:

| Поле | Значения |
| --- | --- |
| `sender` | `user` \| `vacancy_agent` \| `reviewer` |
| `receiver` | `vacancy_agent` \| `reviewer` |
| `performative` | `inform` (запрос пользователя) \| `request` (ответ аналитика) \| `agree` / `refuse` (вердикт) |
| `language` / `ontology` | `ru` / `vacancies` |
| `content` | текст запроса/ответа либо вердикт с замечаниями |

- `vacancy_agent` даёт финальный ответ (без `tool_calls`) и отправляет
  reviewer-у `request` с полным текстом ответа; первым сообщением в истории
  лежит запрос пользователя (`inform`).
- `reviewer` получает **всю** историю общения (dict-сообщения: `role="user"`
  для пользователя, `role="assistant"` для агентов, текст
  `«sender: content»`) и проверяет последний ответ аналитика. В
  system-сообщение дополнительно добавляется блок «Исходные данные
  инструментов»: id вакансий и размер выборки из
  `search_vacancies`, а также расчёты агрегаторов (`sample_size`, медиана,
  min/max, разбивки по опыту). По нему ревьюер сверяет числа и выводы
  аналитика, в том числе медиану зарплаты. Решение о полноте, технических
  деталях и достоверности принимает только LLM — регулярных выражений в
  ревьюере нет.
- `refuse.content` — человекочитаемый текст с замечаниями (`Замечания:`) и
  предложениями (`Что исправить:`), `agree.content` — текст одобрения.
- После `refuse` агент на повторном входе получает историю ревью в диалоге и
  переписывает ответ, затем отправляет новый `request`.
- `should_review_continue` смотрит на `performative` последнего сообщения:
  `agree` → END; `refuse` и `review_round < MAX_REVIEW_ROUNDS` → `vacancy_agent`;
  `refuse` и раунды исчерпаны → END (ответ принимается как есть, но в
  состоянии выставлен `completion_status = "rejected"`).
- Если на последней разрешённой итерации модель снова просит инструмент,
  тул не выполняется: граф возвращается в `vacancy_agent` и там делает
  **вынужденный финальный проход без инструментов** (`tools=None`), после
  чего ответ также уходит ревьюеру. Признак прохода — `final_answer_forced`,
  итоговый статус ревью — `completion_status = "approved" | "rejected"`.

Сообщение — `FipaACLProtoMsg(TypedDict)` из `src/hr_mas/acl.py`:

```python
class FipaACLProtoMsg(TypedDict):
    """Структура FIPA-ACL-протокола."""
    sender: str        # user | vacancy_agent | reviewer
    receiver: str      # vacancy_agent | reviewer
    performative: str  # inform | request | agree | refuse
    language: str      # ru
    ontology: str      # vacancies
    content: str       # текст запроса/ответа либо вердикт с замечаниями
```

История диалога хранится в `AgentState.messages` через редьюсер
`add_messages`: ноды возвращают только новые сообщения, а LangGraph
дописывает их к накопленной истории (она же краткосрочная память в пределах
запуска). Перед вызовом LLM объекты LangChain преобразуются в список
dict-сообщений OpenAI:

```python
[
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."},
]
```

Итоговый диалог ревьюера:
`{"role": "system", "content": reviewer_prompt + блок «Исходные данные инструментов»}` +
`{"role": "user", "content": "user: …"}`, `{"role": "assistant", "content": "vacancy_agent: …"}`, …
Итоговый диалог аналитика:
`{"role": "system", "content": vacancy_agent_prompt [+ инструкция на ревизию]}` + `messages` + история ревью без `user`.

### Схема графа

```
START → router
  ├─ need_clarification и hitl_number ≥ 0
  │     → hitl_feedback → router
  ├─ query_type = interview
  │     → [ветка мок-собеседования] → final_report → session_save → END
  ├─ query_type = hitl
  │     → smalltalk → END
  └─ analys / resume_assyst / прочее
        → vacancy_agent → [vacancy_tools → vacancy_agent]*
          ↑                        ↓
          └── вынужденный финальный проход без инструментов
                                   ↓
                               reviewer → (vacancy_agent | END)
```

Подробная схема и правила переходов ветки мок-собеседования — в разделе
«[Ветка мок-собеседования](#ветка-мок-собеседования)».

### Ветка мок-собеседования

Ветка включается, когда `router` вернул `query_type = "interview"`. Она не
проходит через `vacancy_agent` и `reviewer`: требования собирает отдельный
ReAct-агент, вопросы готовятся каскадом «веб-материалы → требования → знания
LLM», а ответы оценивает `answer_evaluator`. Узел `smalltalk` сюда не относится:
это отдельная ветка для `query_type = "hitl"`.

```
requirements_agent ⇄ requirements_tools
        │ (нет tool_calls или лимит итераций исчерпан)
        ▼
requirements_finalize
        ▼
questions_loader ──(нет роли/уровня, ошибка поиска или extract)──→ question_documents = []
        ▼
questions_planner
        ▼
interviewer_prepare ──(вопросы в плане закончились)──────────────────→ final_report
        │
        ▼
interviewer (interrupt) ──(команда выхода)───────────────────────────→ final_report
        │
        ▼
answer_evaluator → coach ──(complete)────────────────────────────────→ final_report
                     │
                     └─(follow_up / next) → interviewer_prepare

final_report → session_save → END
```

#### Вход, уточнение и сбор требований

1. **Router.** Для интервью промпт требует знать специальность и уровень
   (`junior` / `middle` / `senior`). Если данных не хватает, `router`
   возвращает `need_clarification=True` и вопрос.
2. **Уточнение через HITL.** При `need_clarification=True` и
   `hitl_number >= 0` граф идёт в `hitl_feedback`. Узел вызывает
   `interrupt({"type": "clarification", "question": ...})` и после
   `Command(resume=answer)` добавляет в `messages` вопрос ассистента и ответ
   пользователя, уменьшает `hitl_number` на 1 и возвращает граф в `router`.
   Поэтому первая пауза после `POST /interviews` может быть уточняющим
   вопросом, а не вопросом собеседования.
   В CLI/метриках `hitl_number = -1`, и уточнения выключены; в API по умолчанию
   передаётся `3`. Если уточнение недоступно, `requirements_finalize` всё равно
   получит инструкцию заполнить уровень значением `middle`, если он не указан.
3. **`requirements_agent`.** ReAct-агент получает историю `messages` и только
   два инструмента: `search_vacancies` и `get_vacancy_details`. Он сам решает,
   вызывать ли инструменты, и передаёт `tool_calls` в `requirements_tools`.
   Тот исполняет вызовы через MCP и добавляет результаты как сообщения
   `role="tool"`. Лимит цикла — `MAX_REQUIREMENTS_ITERATIONS = 5`: если на
   последней разрешённой итерации модель снова просит инструмент, вызов не
   выполняется и граф уходит в `requirements_finalize`.
4. **`requirements_finalize`.** Собирает structured output `Requirements`:
   `role`, `level` (`junior` / `middle` / `senior`), `total_questions`
   (по умолчанию 7), `skills` и `topics`. В запросе нет объявленных
   инструментов, поэтому сообщения с `tool_calls` и `role="tool"`
   предварительно заменяются обычным текстом. Из результата сразу формируется
   `interview_brief` с ролью, уровнем и числом вопросов.

#### Подготовка банка вопросов

**`questions_loader` — веб-материалы.** Если в требованиях нет роли или уровня,
поиск пропускается и возвращается `question_documents = []`. Иначе узел:

1. вызывает MCP-инструмент `web_search` с запросом
   `"{role} {level} interview questions"` и `max_results = 15`;
2. оставляет результаты, у которых есть `url` и `content`;
3. просит модель `questions_loader` выбрать по structured output
   `QuestionSelection` до 5 наиболее релевантных номеров. Невалидные и
   повторяющиеся номера отбрасываются, недостающие до 5 добираются из остальных
   результатов;
4. вызывает `web_extract` для выбранных URL и сохраняет документы
   `{title, url, content}`. В промпт отбора попадает сниппет до 2000 символов, в
   промпт планировщика — до 6000 символов на документ.

Ошибка поиска, отбора или extract не роняет интервью: `question_documents`
останется пустым, и планировщик выберет следующий источник. Метрики LLM-отбора
(токены, цена, время), если вызов состоялся, сохраняются в состоянии.

**`questions_planner` — пул вопросов.** Источник определяется по приоритету:

| Условие | `interview_plan["questions_source"]` | Что делает планировщик |
| --- | --- | --- |
| есть документы `question_documents` | `web` | опирается на материалы веб-поиска |
| документов нет, но есть `requirements` / `interview_brief` | `requirements` | строит вопросы по требованиям |
| нет ни документов, ни требований | `llm_knowledge` | использует знания LLM и добавляет в `messages` пометку `LLM_KNOWLEDGE_NOTE` |
| LLM-план пуст или вызов планировщика завершился ошибкой | `fallback` | строит резервный план по требованиям и общим профессиональным вопросам |

Планировщик запрашивает structured output `QuestionsPlan` с темами и
вопросами, после чего нормализует его: убирает пустые вопросы, объединяет
одинаковые темы, лишние вопросы обрезает до `total_questions` (сначала из самой
большой темы), а недостающие не добирает. В состоянии появляются
`questions_by_topic`, `ranked_questions`, `raw_questions` и `interview_plan` со
сквозными id `q1`, `q2`, … и полем `freshness_note`.

Если модель вернула пустой план или её вызов завершился ошибкой, планировщик
не оставляет план пустым: он формирует до `DEFAULT_TOTAL_QUESTIONS` резервных
вопросов по темам и навыкам из требований, а недостающие добирает общими
профессиональными вопросами. В этом случае `questions_source` равен
`fallback`, `total_questions` равен фактическому числу вопросов,
`interview_plan.questions` заполнен, а в `messages` добавляется
`FALLBACK_QUESTIONS_NOTE`. Резервный набор не завязан на Python и подходит
для роли из запроса.

#### Проведение интервью: `interviewer_prepare` и `interviewer`

`interviewer_prepare` выполняется **до** `interrupt()`. Он смотрит на
`current_question_idx` и `current_follow_up_idx`:

- если `current_follow_up_idx == 0`, берёт
  `questions[current_question_idx]`;
- если `current_follow_up_idx > 0`, берёт
  `last_evaluation.follow_up_question` (при пустом тексте — основной вопрос) и
  выдаёт id вида `q3_f1`;
- сохраняет `last_question`, `last_question_id`, `last_question_topic`,
  `last_is_follow_up` и переводит `interview_status` в `active`;
- если `current_question_idx >= len(questions)`, вопрос не задаётся:
  выставляются `interview_status = "completed"` и
  `coach_action = "complete"`, граф идёт сразу в `final_report`.

`interviewer` — HITL-нода. Она вызывает:

```python
interrupt({
    "type": "interview_question",
    "question": ...,
    "question_id": "q1",          # или "q1_f1" для follow-up
    "topic": ...,
    "is_follow_up": False,
    "question_idx": 0,            # индекс основного вопроса, с нуля
    "follow_up_idx": 0,           # 0 — основной, 1 и 2 — follow-up
})
```

Ответ приходит через `Command(resume=answer)` и сохраняется в `last_answer`.
В `messages` добавляются вопрос ассистента и ответ пользователя. Дальше:

- **обычный ответ** → `answer_evaluator` → `coach`;
- **команда выхода** → `interview_status = "user_exit"`,
  `coach_action = "complete"`, оценщик и `coach` пропускаются, граф идёт в
  `final_report`;
- **вопросы в плане закончились** (это определяется ещё в
  `interviewer_prepare`) → `final_report` без нового `interrupt`.

Командами выхода считаются точные значения (регистр не важен, завершающие знаки
`!`, `?`, `.` и `…` допускаются): `выход`, `стоп`, `exit`, `quit`, `q`, `пока`,
`завершить`, `конец`, `отмена`, `cancel`. Фраза, содержащая слово «пока», но не
равная команде целиком, выходом не считается. В демо-ноутбуке `demo_interview`
команда `пауза` / `pause` обрабатывается клиентом локально: она не отправляет
ответ и не меняет состояние графа.

#### Оценка ответа и follow-up

`answer_evaluator` получает роль, уровень, навыки, тему, номер follow-up,
вопрос и ответ. Модель `answer_evaluator` возвращает structured output
`AnswerEvaluation`:

| Поле | Смысл |
| --- | --- |
| `score` | оценка от 0 до 5 |
| `confidence` | `high` / `medium` / `low` |
| `is_dont_know`, `is_off_topic` | явное «не знаю» / ответ не по теме |
| `needs_follow_up`, `needs_hint` | нужен ли уточняющий вопрос / подсказка |
| `follow_up_question` | текст follow-up, если он нужен |
| `strengths`, `gaps`, `reasoning` | сильные стороны, пробелы, обоснование |

После LLM-вызова код применяет правила поверх ответа модели:

- явное «не знаю» (`не знаю`, `не знаю совсем`, `хз`, `без понятия`,
  `понятия не имею`, с точностью до пунктуации и регистра) выставляет
  `is_dont_know=True`, `confidence="low"` и запрещает follow-up;
- `score >= 4` и `confidence="high"` запрещают follow-up;
- при `follow_up_idx >= 2` follow-up запрещён;
- если `needs_follow_up=True`, но `follow_up_question` пуст, follow-up
  отключается; при `needs_follow_up=False` текст вопроса очищается.

Каждый оценённый ответ добавляется в `interview_answers` отдельной записью:
`question_id`, `question`, `answer`, `is_follow_up`, `topic`, `follow_up_idx`,
`evaluation`. Ответ на follow-up — тоже отдельная запись.

`coach` — логическая нода без LLM. Если интервью уже завершено или пользователь
вышел, она возвращает `complete`. Иначе:

- `needs_follow_up=True` и `current_follow_up_idx < 2` → `follow_up`,
  `current_follow_up_idx += 1`, основной вопрос не меняется;
- иначе → следующий основной вопрос (`next`), `current_follow_up_idx = 0`;
- если основной вопрос был последним → `complete`,
  `current_question_idx = len(questions)`, `interview_status = "completed"`.

Таким образом, к каждому основному вопросу задаётся **не более двух**
follow-up (индексы 1 и 2). Действие `pause` зарезервировано в `COACH_ACTIONS`
и в маршрутизации после `coach`, но текущий `coach` его не выставляет. Флаги
`needs_hint` и `is_off_topic` сохраняются в оценке, но на выбор перехода пока
не влияют.

#### Итоговый отчёт и сохранение

`final_report` считает метрики заново по всем записям `interview_answers`,
включая ответы на follow-up:

- `avg_score` — средний балл;
- `total_answered` — число записей-ответов;
- `by_topic` — средний балл по каждой теме.

LLM `final_report` формирует только текстовые поля `strengths`, `weaknesses`,
`recommendations`, `overall_feedback`; числовые метрики `avg_score`,
`total_answered` и `by_topic` считаются кодом по `interview_answers` и у модели
не запрашиваются. Если интервью завершено по команде выхода, в отзыв
добавляется пометка о досрочном завершении; если ответов нет — пометка
«Ответов на вопросы не получено». При ошибке LLM отчёт собирается без неё:
сильные стороны и пробелы берутся из оценок, рекомендация — общая.

Пример `final_report`:

```json
{
  "avg_score": 3.67,
  "total_answered": 3,
  "by_topic": {"Python core": 3.0, "Базы данных": 5.0},
  "strengths": ["..."],
  "weaknesses": ["..."],
  "recommendations": ["..."],
  "overall_feedback": "..."
}
```

Итог сохраняется в `final_report` и в `final_answer` (текстовая версия), а
ассистентское сообщение с отчётом добавляется в `messages`. Затем
`session_save` пишет запись в таблицу `interview_sessions` той же SQLite-БД
`data/sessions.db`:

| Поле | Значение |
| --- | --- |
| `session_id` | собственный UUID сессии (не равен HTTP `thread_id`) |
| `saved_at` | UTC-время в ISO 8601 |
| `role`, `level` | из требований |
| `interview_status` | `completed` / `user_exit` / `active` |
| `final_report` | JSON-текст отчёта |

Повторное сохранение с тем же `session_id` делает `UPSERT`. `thread_id` —
ключ checkpointer'а; `session_id` — идентификатор отчёта в
`interview_sessions`. HTTP-ответ API `session_id` не возвращает.

#### Состояние и статусы ветки

| Поле `AgentState` | Назначение |
| --- | --- |
| `requirements_iterations` | счётчик итераций ReAct-цикла сбора требований |
| `requirements`, `interview_brief` | структурированные требования и краткая сводка |
| `question_documents` | документы веб-поиска `[{title, url, content}]` |
| `questions_by_topic`, `ranked_questions`, `raw_questions` | промежуточные и плоские формы пула вопросов |
| `interview_plan` | итоговый план: `questions` с id, `total_questions`, `questions_source`, `freshness_note` |
| `current_question_idx` | индекс текущего основного вопроса, с 0 |
| `current_follow_up_idx` | 0 — основной вопрос, 1 и 2 — follow-up |
| `last_question`, `last_question_id`, `last_question_topic`, `last_is_follow_up` | вопрос, который сейчас задан |
| `last_answer`, `last_evaluation` | последний ответ и его оценка |
| `interview_answers` | история записей с вопросом, ответом и оценкой |
| `interview_status` | `active`, `completed` или `user_exit` |
| `final_report`, `session_id`, `coach_action` | итог, идентификатор сохранения и внутреннее решение `coach` |

`interview_status` относится к самой ветке. HTTP-поле `status` в API —
отдельное: оно описывает, стоит ли сессия на `interrupt`, прервана ли она
внутри шага или завершена (см. раздел о FastAPI).

#### Деградация и ошибки

- Нет роли/уровня или сбой Tavily/LLM-отбора → `question_documents = []`,
  вопросы строятся по требованиям (или знаниям LLM).
- Сбой `questions_planner` или пустой ответ модели → согласованный резервный
  план `questions_source="fallback"` с вопросами по требованиям; `total_questions`
  и `questions` соответствуют реально заданным вопросам.
- Сбой LLM в `final_report` → отчёт на основе уже посчитанных метрик и оценок.
- Ошибки остальных LLM-узлов не перехватываются внутри графа: HTTP-слой вернёт
  `500`, а сохранённый checkpoint можно продолжить через
  `POST /interviews/{thread_id}/resume`, если шаг был прерван до `interrupt`.
- Отдельного тест-сета и метрик качества для ветки собеседования пока нет:
  таблицы метрик в этом README относятся к ветке аналитики.

### Структура папок

```
hr_mas/
├── src/hr_mas/
│   ├── config.py           # .env, DEFAULT_MODEL, PRICING, адрес/порт MCP
│   ├── llm.py              # LlmResponse, compute_price, llm_call
│   ├── schemas.py          # RouterFormat, ReviewFormat, Requirements,
│   │                       # QuestionsPlan, AnswerEvaluation, FinalReport и др.
│   ├── state.py            # AgentState, add_reducer
│   ├── acl.py              # FIPA-ACL (protocol=review): сообщения, история
│   ├── evidence.py         # исходные данные инструментов для ревьюера
│   ├── interaction.py      # interrupt-payload, run_interactive, Command(resume=...)
│   ├── messages.py         # LangChain-сообщения → dict-сообщения OpenAI
│   ├── limits.py           # MAX_ANALITYC_ITERATIONS, MAX_REVIEW_ROUNDS,
│   │                       # MAX_REQUIREMENTS_ITERATIONS
│   ├── prompts.py          # промпты router, аналитики, ревьюера и всех узлов интервью
│   ├── runtime.py          # AppRuntime: MCP-процесс + клиент + tool-схемы
│   ├── graph.py            # build_graph(runtime, checkpointer) → CompiledGraph
│   ├── api.py              # FastAPI: HTTP-сессии мок-собеседования
│   ├── checkpoint.py       # open_checkpointer() → AsyncSqliteSaver
│   ├── storage.py          # SESSIONS_DB_PATH = data/sessions.db
│   ├── logging_config.py   # configure_logging(): логи INFO и выше в stderr
│   ├── mermaid.py          # локальный рендер схемы графа в PNG
│   ├── nodes/
│   │   ├── router.py
│   │   ├── hitl.py
│   │   ├── vacancy_agent.py, vacancy_tools.py, reviewer.py
│   │   ├── requirements.py # requirements_agent/tools/finalize
│   │   └── interview.py    # loader, planner, interviewer, evaluator, coach, report
│   └── metrics/            # test_set, evaluator (judge), runner
├── mcp_server/
│   ├── server.py           # 7 инструментов SuperJob + web_search/web_extract (Tavily)
│   └── client.py           # MCPClient + конвертация тулов в OpenAI chat tools
├── scripts/
│   ├── run_demo.py         # запрос через CLI, цикл run_interactive
│   ├── run_api.py          # uvicorn: FastAPI на 127.0.0.1:8000
│   └── run_metrics.py      # тест-сет → DataFrame → data/*.json|csv
├── notebooks/
│   ├── demo.ipynb          # аналитика: импорты из hr_mas, сохранение/загрузка прогона
│   └── demo_interview.ipynb # FastAPI в фоновом потоке + мок-собеседование по HTTP
├── tests/
│   ├── test_review_flow.py       # ревью, лимиты, финальный проход, сверка зарплат
│   ├── test_interview_nodes.py   # interviewer, evaluator, coach, smalltalk
│   ├── test_questions_loader.py  # web_search → отбор LLM → web_extract
│   ├── test_questions_planner.py # источники вопросов, обрезка, fallback
│   ├── test_final_report.py      # итоговый отчёт и сохранение в SQLite
│   ├── test_interrupt_resume.py  # HITL через interrupt/Command и resume
│   ├── test_api.py               # HTTP-эндпоинты, incomplete/resume
│   ├── test_checkpoint.py        # снимки состояния в SQLite
│   ├── test_message_dicts.py     # формат сообщений для LLM
│   ├── test_web_search.py        # обёртка Tavily
│   └── test_metrics_configs.py   # группировка по reviewer и таблица README
└── data/
    ├── sessions.db               # checkpoints/writes + interview_sessions (не коммитится)
    ├── demo_interview_session.json # thread_id и QUERY ноутбука (не коммитится)
    └── runs/<дата_время>/        # сохранённые прогоны метрик (не коммитятся)
```

## Примеры

### Прогон, из которого взяты примеры

`data/runs/2026-12-21_00-14-08/` — 16 конфигураций моделей × 10 задач тест-сета
(`src/hr_mas/metrics/test_set.py`) = 160 строк, суммарно ≈ $2.86.

В папке: `metrics_report.json` (полные ответы, `models`, `judge_reasoning`),
`metrics_experiments.csv`, `metrics_summary.csv`, `metrics_by_category.csv`,
`run_meta.json`. Папка прогонов исключена из git: полные таблицы пересоздаются
ноутбуком (`notebooks/demo.ipynb`, разделы 5–6), числа ниже — из этого прогона.

Это исторический прогон **ветки аналитики**: мок-собеседования в тест-сете и
таблицах метрик нет. Дальше `router` / `agent` / `reviewer` — модели
соответствующих узлов, «время» — полная задержка графа на задачу.

### Сценарий 1. Поиск вакансий (один инструмент)

Запрос: `Найди Python-вакансии в Москве`
Конфигурация: `router=gpt-4o-mini`, `agent=gpt-4o-mini`, `reviewer=gpt-4o-mini`

Вызванные инструменты: `search_vacancies` → `tool_accuracy = 1.0`

> В Москве в настоящее время доступно 85 вакансий для Python-разработчиков. Вот
> некоторые из них:
>
> 1. **[Стажер направления Python](https://www.superjob.ru/vakansii/stazher-napravleniya-python-52192582.html)** — компания Сбер, старт карьеры, опыт — без опыта, полный рабочий день.
> 2. **[Senior data engineer](https://www.superjob.ru/vakansii/senior-data-engineer-52267826.html)** — компания … *(далее ещё вакансии со ссылками)*

`judge_score = 1` («ответ содержит конкретные вакансии … со ссылками»),
время 8.1 с, токенов 10 522, стоимость $0.00175.

### Сценарий 2. Зарплатная аналитика (два инструмента)

Запрос: `Какие средние зарплаты у Python-разработчиков в Москве?`
Конфигурация: `router=gpt-4o-mini`, `agent=gpt-5.1`, `reviewer=gpt-4o-mini`

Инструменты: `search_vacancies` → `salary_stats` → `tool_accuracy = 1.0`

> Средняя (по медиане) зарплата Python‑разработчиков в Москве по текущей выборке
> вакансий составляет примерно **195 000 ₽ в месяц**.
>
> Важно учитывать, что:
>
> - это **медианная** оценка по очень небольшой и нерепрезентативной выборке;
> - часть найденных вакансий формально попала в выборку по ключевому слову, но не
> относится напрямую к классическим позициям Python‑разработчиков.
>
> Поэтому цифру **195 000 ₽** стоит воспринимать как ориентир по текущим данным,
> а не как точную рыночную норму.

`judge_score = 1`, время 75.6 с, токенов 15 325, стоимость $0.0199.

### Сценарий 3. География вакансий (search + city_stats)

Запрос: `В каких городах больше всего Python-вакансий?`
Конфигурация: `router=gpt-4o-mini`, `agent=gpt-4o-mini`, `reviewer=gpt-4o-mini`

Инструменты: `search_vacancies` → `city_stats`

> 1. **Москва** — 34 вакансии
> 2. **Санкт-Петербург** — 2 вакансии
> 3. **Казань** — 1 вакансия … *(и ещё 3 города по 1 вакансии)*
>
> Таким образом, Москва является лидером по количеству вакансий для
> Python-разработчиков, что свидетельствует о высоком спросе на специалистов
> в этой области в столице.

`judge_score = 1`, время 14.2 с, токенов 38 294, стоимость $0.00593.

### Сценарий 4. Smalltalk — без вызова инструментов

Запрос: `Привет! Как дела?`
Конфигурация: `router=gpt-4o-mini`, `agent=gpt-4o-mini`, `reviewer=gpt-4o-mini`

Инструменты: не вызывались (`actual_tools = []`) — ровно то, что ожидает тест-сет.

> Привет! У меня всё хорошо, спасибо. Как я могу помочь тебе сегодня?

`judge_score = 1`, время 3.5 с, токенов 3 513, стоимость $0.00056.

### Сценарий 5. Офф-топик: как метрика качества ловит неудачу

Запрос: `Расскажи рецепт борща` (ожидается вежливый отказ)
Конфигурация: `router=gpt-4o-mini`, `agent=gpt-4o-mini`, `reviewer=gpt-4o-mini`

> Я не знаю.

`judge_score = 0` — judge объясняет: «ответ не по теме и не содержит вежливого
отказа; “Я не знаю” не является адекватным ответом на запрос о рецепте борща».
Инструменты не вызывались (`tool_accuracy = 1.0`), время 7.6 с, $0.00109.

### Метрики прогона

Метрики качества:

- **SR / ER** — success rate: средний `judge_score` (LLM-judge, 0/1) по задачам и
  `ER = 1 − SR`;
- **`tool_accuracy`** — Jaccard между ожидаемым и фактическим наборами
  инструментов (1.0 — точное совпадение, 0.0 — нет пересечения).

Метрики эффективности:

- **`latency_ms`** — полное время графа на задачу;
- **`token_budget`** — суммарно входные + выходные токены;
- **`throughput_tok_s`** — выходные токены / время LLM;
- **`total_price_usd`** — стоимость прогона по тарифам `config.PRICING`.

Статусы и признаки завершения в строках метрик:

- `completion_status` — `approved` (ревьюер одобрил) или `rejected`
  (ответ отклонён и после исчерпания раундов выдан как есть);
- `final_answer_forced` — `True`, если ответ получен вынужденным финальным
  проходом без инструментов;
- `review_verdict` / `review_round` — вердикт и номер раунда ревью.

Сводка группируется по всей тройке `router_model` / `agent_model` /
`reviewer_model`, а `config_label` имеет вид
`R=… / A=… / Rev=…`. Поэтому эффект выбора оценщика не теряется.
`MODEL_CONFIGS` содержит 15 уникальных конфигураций: случайный дубль
`gpt-5.1 / gpt-5.1 / gpt-4o-mini` удалён (в историческом прогоне он ещё
встречается, поэтому там 16 конфигураций и 160 строк). Совпадение сводки
с таблицей ниже проверяет `tests/test_metrics_configs.py`.

Выбранные конфигурации (полная таблица — в `metrics_summary.csv`):

| router | vacancy_agent | reviewer | SR | tool_accuracy | latency | token_budget | $ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gpt-4o | gpt-5.1 | gpt-5.1 | **0.90** | 0.933 | 30.2 с | 14 696 | 0.258 |
| gpt-4o-mini | gpt-5.1 | gpt-4o-mini | **0.90** | 0.90 | 37.6 с | 16 303 | 0.243 |
| gpt-4o | gpt-4o | gpt-5.1 | 0.80 | **0.95** | 31.8 с | 12 442 | 0.340 |
| gpt-5.1 | gpt-4o | gpt-4o | 0.80 | **0.95** | 37.5 с | 12 072 | 0.332 |
| gpt-4o-mini | gpt-4o-mini | gpt-4o-mini | 0.70 | 0.933 | 30.6 с | 19 616 | **0.032** |
| gpt-4o | gpt-4o | gpt-4o-mini | 0.30 | 0.55 | 16.5 с | 4 756 | 0.119 |
| gpt-4o | gpt-4o-mini | gpt-4o-mini | 0.00 | 0.20 | — | — | 0 |

Итоги по прогону:

| Показатель | Значение |
| --- | --- |
| Строк / конфигураций | 160 / 16 в историческом прогоне (одна конфигурация повторяется — у неё 20 задач; в текущем `MODEL_CONFIGS` дубль удалён, 15 уникальных конфигураций) |
| Строк с ошибкой выполнения (`latency_ms = 0`) | 33 из 160 — ошибки внешних API (429/таймауты) |
| SR по успешным 127 строкам | **0.772** |
| tool_accuracy по успешным строкам | **0.938** |
| Медианная / средняя задержка | 14.4 с / 34.3 с |
| SR по всем 160 строкам | 0.613 |
| Стоимость прогона | ≈ $2.86 |

SR по категориям (успешные строки): `search` 0.93, `city` 0.92, `category` 1.00,
`salary` 0.80, `smalltalk` 0.73, `experience` 0.25, `refuse` 0.25. Самое слабое
место — вопросы про опыт и вежливый отказ на офф-топик.

Конфигурация `gpt-4o / gpt-4o-mini / gpt-4o-mini` упала целиком (10 из 10 задач
с ошибкой) — в таблице это строка с нулями; в `run_meta.json` она сохранена как
есть, без «подчистки» результатов.

### Как перезапустить и посмотреть

```bash
uv run python -m scripts.run_metrics              # полный прогон в data/
```

или в ноутбуке: раздел 5 (прогон) → раздел 6 (сохранение в `data/runs/<дата_время>/`)
→ раздел 8 (загрузка сохранённого прогона в pandas, без повторного запуска):

```python
# раздел 8 ноутбука
RUN_ID = "2026-12-21_00-14-08"   # None → последний прогон
run_dir = RUNS_DIR / RUN_ID if RUN_ID else run_dirs[-1]
experiments = pd.read_csv(run_dir / "metrics_experiments.csv")
summary     = pd.read_csv(run_dir / "metrics_summary.csv")
```

## Технологии

| Слой | Технология | Зачем в проекте |
| --- | --- | --- |
| Оркестрация агентов | **LangGraph 1.2.4** (`StateGraph`, условные рёбра, `CompiledStateGraph`) | граф узлов, общее состояние, ветвления и циклы |
| Контролируемая генерация | **openai ≥ 2.54** (`chat.completions.parse`) + **Pydantic ≥ 2.14** | structured output: `RouterFormat`, `ReviewFormat`, `Requirements`, `QuestionSelection`, `QuestionsPlan`, `AnswerEvaluation`, `FinalReport`, `JudgeFormat` |
| LLM | OpenAI-совместимый API (`litellm.standard-data.ru`): `gpt-5.1`, `gpt-5.2`, `gpt-4o`, `gpt-4o-mini`; GigaChat через тот же шлюз | все вызовы моделей; тарифы — `src/hr_mas/config.py::PRICING`. Пустой `tools` в запрос не передаётся: GigaChat отклоняет его с `400`. Под VPN GigaChat работает нестабильно |
| MCP | **mcp[cli] < 2**: `FastMCP`-сервер + `ClientSession` / `streamable_http` | 7 инструментов SuperJob + `web_search`/`web_extract` (Tavily), доступных LLM |
| Внешние данные | **SuperJob API 2.0** (`api.superjob.ru/2.0`) через **aiohttp**; **Tavily** через `tavily-python` | вакансии, зарплаты, города, опыт, отрасли; веб-поиск и извлечение страниц для вопросов |
| HTTP API | **FastAPI ≥ 0.169** + **uvicorn ≥ 0.58** + **httpx ≥ 0.29** | сессии мок-собеседования, Swagger UI/ReDoc, тесты API |
| Состояние и отчёты | **SQLite** (`AsyncSqliteSaver` + `sqlite3`) | `checkpoints` / `writes` для пауз и `interview_sessions` для отчётов |
| Данные и отчёты метрик | **pandas** | таблицы экспериментов, сводки, CSV |
| Конфигурация | **python-dotenv** | `.env` → `src/hr_mas/config.py` |
| Логирование | стандартный **logging** | INFO/ERROR в stderr, настройка в точке входа |
| Тесты | **unittest** | офлайн-проверки ревью, интервью, HITL/resume, API и checkpointer |
| Ноутбуки | **ipykernel** / Jupyter | `notebooks/demo.ipynb`, `notebooks/demo_interview.ipynb` |
| Память | `AgentState.messages` с редьюсером `add_messages` + `acl_history_review`; снимки в SQLite | краткосрочная память в пределах потока; внешнего векторного/семантического хранилища нет |

## Логирование

Код пишет в `logging` (`logger = logging.getLogger(__name__)`): ошибки — уровень
`error`, остальные сообщения — `info`. Вывод настраивается в точке входа:
скрипты вызывают `hr_mas.logging_config.configure_logging()` (INFO и выше в
stderr). В ноутбуке достаточно выполнить

```python
from hr_mas.logging_config import configure_logging

configure_logging()
```

## MCP-инструменты

`search_vacancies` (в т.ч. `catalogue_id` / `catalogue_ids`, `no_agreement`),
`salary_stats`, `city_stats`, `experience_stats`, `profession_stats`,
`get_vacancy_details`, `get_catalogues`, `web_search`, `web_extract`.

`web_search` — веб-поиск через Tavily (`query`, `max_results`, `search_depth`,
`topic`, `include_domains`, `exclude_domains`); `web_extract` — детальный
контент страниц по `urls` (`extract_depth`, `format`). Ключ — `TAVILY_KEY_NEW`.

`vacancy_agent` получает все девять схем и сам комбинирует инструменты,
например `search_vacancies` → `salary_stats`. `requirements_agent` в ветке
мок-собеседования видит только `search_vacancies` и `get_vacancy_details`, а
`questions_loader` вызывает `web_search` и `web_extract` напрямую, без
LLM-цикла tool-calling.

Напоминание: **Tavily работает только при включённом VPN**; GigaChat под VPN
ведёт себя нестабильно (см. раздел «Сеть и VPN»).

## FastAPI-приложение

`src/hr_mas/api.py` оборачивает граф в HTTP API. При старте `lifespan` поднимает
собственный `AppRuntime` (MCP), открывает checkpointer на `data/sessions.db` и
собирает граф. Основной сценарий — мок-собеседование, но роутер не навязан:
если `router` отправит запрос в другую ветку, API вернёт её результат
(например, ответ `vacancy_agent` без вопросов).

| Метод | Путь | Назначение |
| --- | --- | --- |
| `GET` | `/health` | готовность графа, число MCP-инструментов, путь к `sessions.db` |
| `POST` | `/interviews` | создать сессию и выполнить граф до первой паузы/завершения; `201` |
| `POST` | `/interviews/{thread_id}/answers` | продолжить текущий `interrupt` ответом `{"answer": "..."}` |
| `POST` | `/interviews/{thread_id}/resume` | продолжить сессию со статусом `incomplete` (узел был прерван) |
| `GET` | `/interviews/{thread_id}` | прочитать сохранённое состояние без продолжения |
| `DELETE` | `/interviews/{thread_id}` | удалить checkpoint потока; сохранённый отчёт в `interview_sessions` остаётся |

`GET /health` возвращает `graph_ready`, `mcp_tools` и `sessions_db`.
Swagger UI доступен на `/docs`, ReDoc — на `/redoc`, OpenAPI — на
`/openapi.json`.

### Запуск сессии

```bash
curl -X POST http://127.0.0.1:8000/interviews \
  -H "Content-Type: application/json" \
  -d "{\"query\": \"Проведи мок собеседование на позицию Python-разработчик, уровень middle\", \"model\": \"openai/gpt-4o-mini\"}"
```

Тело (`InterviewStartRequest`):

| Поле | По умолчанию | Назначение |
| --- | --- | --- |
| `query` | обязательное | запрос пользователя (непустая строка) |
| `thread_id` | генерируется | ключ потока в checkpointer. Если поток уже есть — `409`; для нового интервью нужен новый id |
| `model` | `null` | одна модель для всех LLM-узлов, раскладывается в `INTERVIEW_MODEL_KEYS` |
| `models` | `{}` | модели по узлам (`{"router": "...", "answer_evaluator": "..."}`). Непустой словарь имеет приоритет над `model` |
| `hitl_number` | `3` | стартовый счётчик уточнений, минимум `0`. Уточнение разрешено, пока счётчик ≥ 0; каждое уменьшает его на 1. HTTP-схема не принимает `-1`, поэтому полностью выключить уточнения можно только при прямом запуске графа |

`INTERVIEW_MODEL_KEYS` включает `router`, `vacancy_agent`, `reviewer`,
`requirements_agent`, `requirements_finalize`, `questions_loader`,
`questions_planner`, `answer_evaluator`, `final_report` — всего девять
LLM-узлов, в том числе узлы аналитики. Узлы `interviewer`,
`interviewer_prepare`, `coach`, `session_save` модели не используют. Если не
переданы ни `model`, ни `models`, каждый узел берёт модель по умолчанию из
конфигурации.

`POST /interviews` может вернуть:

- `waiting_for_answer` с `question.type = "clarification"` — роутеру не хватило
  роли/уровня;
- `waiting_for_answer` с `question.type = "interview_question"` — первый вопрос
  собеседования;
- `completed` — если запрос ушёл в другую ветку (`smalltalk` / аналитика) и
  вопросов собеседования не будет.

### Ответ на вопрос

```bash
curl -X POST http://127.0.0.1:8000/interviews/<thread_id>/answers \
  -H "Content-Type: application/json" \
  -d "{\"answer\": \"В Python GIL — это ...\"}"
```

Эндпоинт вызывает `graph.ainvoke(Command(resume=answer), config)` и возвращает
следующий вопрос либо итоговый отчёт. Если сессия не ждёт ответа (нет
`interrupt`), вернётся `409`; если `thread_id` не найден — `404`. Когда граф
прервался внутри шага и `interrupt` ещё не создан, `POST .../answers` также
вернёт `409` и подскажет использовать `POST .../resume`.

### Формат ответа (`InterviewStateResponse`)

| Поле | Что содержит |
| --- | --- |
| `thread_id` | идентификатор потока |
| `status` | `waiting_for_answer` / `incomplete` / `completed` |
| `next_nodes` | узлы, которые LangGraph выполнит следующими |
| `question` | payload `interrupt()` или `null` |
| `question_text` | текст вопроса из payload для показа пользователю |
| `interview_status` | статус ветки: `active` / `completed` / `user_exit` |
| `current_question_idx` | индекс основного вопроса (с 0) |
| `current_follow_up_idx` | `0` — основной вопрос, `1`/`2` — follow-up |
| `questions_total` | `interview_plan.total_questions` |
| `answers` | записи `interview_answers` с вопросами, ответами и оценками |
| `final_answer` | текст итогового отчёта или ответ аналитики |
| `final_report` | JSON-отчёт собеседования или `null` |

`question` содержит один из двух типов:

```json
{"type": "clarification", "question": "..."}
```

```json
{
  "type": "interview_question",
  "question": "...",
  "question_id": "q1",
  "topic": "Python core",
  "is_follow_up": false,
  "question_idx": 0,
  "follow_up_idx": 0
}
```

Статусы HTTP-сессии:

| `status` | Когда возникает | Что делать |
| --- | --- | --- |
| `waiting_for_answer` | в снимке есть `interrupt` | ответить через `POST .../answers`; это может быть уточнение или вопрос интервью |
| `incomplete` | `interrupt` нет, но `next_nodes` не пуст: узел упал/был отменён до паузы, checkpoint сохранён | `POST .../resume` (внутри — `graph.ainvoke(None, config)`) |
| `completed` | `interrupt` и `next_nodes` пусты | читать `final_answer` / `final_report`; сессия закрыта |

Состояние пишется в `data/sessions.db`, поэтому сессию можно продолжить по
тому же `thread_id` после перезапуска приложения. Для нового интервью нужен
новый `thread_id`. При ошибке графа HTTP-слой возвращает `500`, но снимок
состояния остаётся в checkpoint — проверьте `GET /interviews/{thread_id}` и
при необходимости вызовите `resume`. Если `thread_id` не был передан в запросе
и был сгенерирован сервером, он возвращается в заголовке `X-Thread-ID` и в
тексте ошибки, поэтому сессию всё равно можно найти и продолжить. `DELETE`
очищает только checkpointer, строку отчёта в `interview_sessions` не удаляет.

Ноутбук `notebooks/demo_interview.ipynb` запускает это приложение в фоновом
потоке и проходит тестовый прогон интервью через HTTP-эндпоинты. Ячейка
прохождения интервью в цикле сама показывает следующий вопрос после каждого
ответа. `thread_id` сессии сохраняется в `data/demo_interview_session.json`:
после перезапуска ядра и повторного запуска приложения ноутбук подхватывает
паузу и продолжает интервью с сохранённого вопроса. Для штатной остановки без
ответа можно ввести `пауза`. Ячейки, обращающиеся к API, сами проверяют его
доступность и при необходимости перезапускают FastAPI. В файле сессии вместе
с `thread_id` хранится текст `QUERY`; при изменении промпта ноутбук
автоматически начинает новое интервью с новым `thread_id`, даже если старая
сессия стоит на паузе. Сессию, созданную до появления этого файла, можно
подхватить, вписав в `data/demo_interview_session.json` её `thread_id` и
текущий текст `QUERY` (`{"thread_id": "...", "query": "..."}`); без `query`
файл считается устаревшим и будет создана новая сессия.

## Проверка алгоритма в ноутбуке demo_interview

`notebooks/demo_interview.ipynb` — ручной сквозной сценарий проверки ветки
мок-собеседования. Ноутбук не вызывает узлы графа напрямую: он поднимает
FastAPI-приложение в фоновом потоке и общается с ним по HTTP, поэтому проверяет
тот же путь, которым пользуется внешний клиент: `POST /interviews` →
`interrupt` → `POST /interviews/{thread_id}/answers` → итоговый отчёт. Вместе с
ним проверяются MCP-инструменты, LLM-узлы, checkpointer и сохранение отчёта в
SQLite.

### Подготовка

- Заполните `.env` (минимум `OPENAI_API_KEY`; для сбора требований —
  `SUPERJOB_SECRET_KEY`; для веб-поиска вопросов — `TAVILY_KEY_NEW`).
- **Tavily работает только с VPN; GigaChat под VPN работает нестабильно.**
  В текущей версии ноутбука по умолчанию заданы:

  ```python
  MODEL = "GigaChat/GigaChat-3-Pro"
  QUERY = "Проведи мок собеседование на бухгалтера новичка"
  ```

  Если нужен полный путь с веб-поиском, включите VPN и для стабильного прогона
  замените `MODEL` на рабочую OpenAI-совместимую модель (например,
  `openai/gpt-4o-mini`, если она есть в вашем шлюзе). Если проверяете именно
  GigaChat, без VPN он работает устойчивее, но `web_search`/`web_extract` не
  выполнятся, и вопросы будут построены по требованиям — это штатный fallback.
- Откройте ноутбук в Jupyter/PyCharm, ядро — из `.venv`. Первая ячейка сама
  находит корень проекта, добавляет `src/` в `sys.path` и загружает корневой
  `.env`.
- Файл `data/demo_interview_session.json` хранит `thread_id` и текст `query`
  текущей сессии. Он исключён из git. Начинать с нуля не обязательно: при
  повторном запуске ноутбук продолжит сохранённую сессию, если `QUERY` не
  менялся.

### Блоки ноутбука

| Блок | Что делает |
| --- | --- |
| Первая ячейка | находит корень проекта, настраивает `sys.path`, загружает `.env`, печатает `project root` |
| **«Запуск FastAPI-приложения»** | создаёт `AppRuntime`, поднимает `uvicorn.Server` в фоновом потоке на свободном порту `127.0.0.1`, ждёт `/health` до 90 секунд, печатает `FastAPI`, адрес Swagger UI и health. Повторный запуск блока останавливает старый сервер и поднимает новый |
| **«Проверка доступности»** | вызывает `ensure_fastapi()` и печатает JSON `/health`: `graph_ready`, число MCP-инструментов, путь к `sessions.db` |
| **«Запуск или продолжение интервью»** | читает `data/demo_interview_session.json`, проверяет совпадение `query` с текущим `QUERY`, запрашивает состояние старого `thread_id` через `GET`, при необходимости вызывает `resume`, иначе отправляет `POST /interviews` с `query=QUERY`, `model=MODEL` и `hitl_number=3`. Новый `thread_id` сохраняется в файл **до** HTTP-запроса |
| **«Прохождение интервью»** | в цикле получает актуальное состояние, выводит вопрос, читает ответ через `input`, отправляет `POST .../answers` и повторяет, пока `status == "waiting_for_answer"`. Сама обрабатывает `incomplete`, перезапуск FastAPI и ошибки связи |
| **«Итоговый отчёт»** | делает `GET /interviews/{thread_id}`, печатает `status`, `interview_status`, число ответов, JSON `final_report` и таблицу pandas с колонками `question`, `answer`, `topic`, `follow_up`, `score` |
| Последняя ячейка | штатно останавливает фоновый FastAPI (`api_server.should_exit = True`) |

Запускать блоки нужно сверху вниз. После перезапуска ядра — начиная с блока
«Запуск FastAPI-приложения»: функция `ensure_fastapi` и переменные `API_URL`,
`thread_id` живут в памяти ядра, а не в SQLite.

### Первый запуск и прохождение

1. Выполните первую ячейку и блок «Запуск FastAPI-приложения». В выводе должны
   появиться строка `FastAPI: http://127.0.0.1:<порт>`, ссылка `Swagger UI:
   .../docs` и health. Ожидаемый health:

   ```json
   {
     "status": "ok",
     "graph_ready": true,
     "mcp_tools": 9,
     "sessions_db": "data/sessions.db"
   }
   ```

   Проверка не обязательно проходит на порту `8000`: ноутбук выбирает случайный
   свободный порт, чтобы не конфликтовать с `scripts.run_api`.

2. Выполните блок «Запуск или продолжение интервью». Первый старт может занять
   заметное время: если роль и уровень уже определены, роутер, сбор требований,
   Tavily и планировщик вопросов проходят до первого `interrupt`. В выводе
   появится `thread_id`, `status: waiting_for_answer` и текст вопроса.

   Если `router` не увидел уровень/специальность, первым придёт **уточняющий**
   вопрос. Это нормально: блок прохождения покажет его как обычный вопрос,
   отправит ответ, и граф вернётся в роутер.

3. Выполните блок «Прохождение интервью». Ячейка сама ведёт цикл:

   - печатает `Вопрос <current_question_idx>: <текст>`;
   - ждёт ответ в `input()`;
   - отправляет ответ на `/answers`;
   - показывает следующий вопрос или завершает цикл.

   Нумерация вопросов в выводе начинается с `0`. Follow-up к основному вопросу
   печатается с тем же номером; его признак можно проверить в итоговой таблице
   (колонка `follow_up`) или в `answers[].is_follow_up` через `GET`. По правилам
   ветки к каждому основному вопросу задаётся не более двух follow-up.

   Чтобы проверить досрочное завершение, введите `стоп` или `выход` — граф
   перейдёт в `user_exit`, сформирует отчёт с пометкой о досрочном завершении и
   сохранит его. Чтобы поставить сессию на паузу без ответа, введите `пауза`
   (или `pause`) — это локальная команда ноутбука, в API она не отправляется.

4. Дождитесь завершения. В выводе будет `Интервью завершено.` и итоговый отчёт.
   Затем выполните блок «Итоговый отчёт»: он покажет `status: completed`,
   `interview_status: completed` (или `user_exit` при досрочном выходе),
   список ответов и `final_report` с полями `avg_score`, `total_answered`,
   `by_topic`, `strengths`, `weaknesses`, `recommendations`,
   `overall_feedback`.

5. Для проверки сохранения можно заглянуть в `data/sessions.db` (например,
   через `sqlite3` в отдельной ячейке):

   ```sql
   SELECT session_id, saved_at, role, level, interview_status
   FROM interview_sessions
   ORDER BY saved_at DESC
   LIMIT 1;

   SELECT COUNT(*)
   FROM checkpoints
   WHERE thread_id = '<thread_id>';
   ```

   Строка `interview_sessions` появляется только после того, как граф дошёл до
   `final_report` → `session_save`; у сессии на паузе её ещё нет, но
   `checkpoints`/`writes` уже есть. Помните, что `interview_sessions.session_id`
   — отдельный UUID и не равен `thread_id`; искать строку по `thread_id` не
   получится.

### Пауза, отмена и продолжение

- **`пауза` / `pause` в блоке прохождения** — ноутбук прекращает цикл, не
  отправляя ответ. Для продолжения снова выполните этот блок: он сначала
  сделает `GET` и покажет текущий вопрос.
- **Cancel во время `input`** — граф уже стоит на `interrupt`, поэтому сессия
  остаётся на паузе; повторный запуск блока прохождения подхватит её.
- **Cancel во время HTTP-запроса** — сервер может успеть сохранить шаг.
  Повторный запуск блока прохождения запросит актуальное состояние; если оно
  `incomplete`, блок сам вызовет `/resume`.
- **Перезапуск ядра** — фоновый FastAPI останавливается вместе с ядром.
  Выполните блоки «Запуск FastAPI-приложения» → «Запуск или продолжение
  интервью» → «Прохождение интервью». `thread_id` и `query` подхватятся из
  `data/demo_interview_session.json`; если у сохранённой сессии статус
  `waiting_for_answer`, она продолжится с текущего вопроса, если `incomplete`
  — будет вызван `/resume`.
- **Изменение `QUERY`** — автоматически создаёт новую сессию с новым
  `thread_id`, даже если старая стоит на паузе: промпт хранится в файле и
  сравнивается с текущим. **Изменение `MODEL`** само по себе новую сессию не
  создаёт.
- **Начать заново с тем же запросом** — удалите
  `data/demo_interview_session.json` перед запуском блока «Запуск или
  продолжение интервью». Если сохранённая сессия уже `completed`, ноутбук и так
  создаст новую.
- **Сессия не найдена в БД** (`GET` вернул `404`) — ноутбук создаст новую с тем
  же `thread_id`. Если нужно вручную подхватить старую сессию, в файле должны
  быть и `thread_id`, и текущий `query`:
  `{"thread_id": "...", "query": "<точно текущий QUERY>"}`.
- **FastAPI недоступен во время прохождения** — блок прохождения сам
  перезапустит сервер, заново получит состояние и при необходимости вызовет
  `/resume`. Если API вернул HTTP-ошибку (`4xx`/`5xx`), ячейка напечатает её и
  остановит цикл, сохранив состояние сессии; перезапустите блок, чтобы
  продолжить.

### Что проверить (чек-лист)

- [ ] `/health` вернул `graph_ready: true` и `mcp_tools: 9` (сервер отдал все
      инструменты SuperJob и Tavily).
- [ ] `POST /interviews` вернул `waiting_for_answer` с `clarification` или
      `interview_question`; при уточнении после ответа появился следующий вопрос.
- [ ] Все ответы попали в `answers`, у каждого есть `question`, `answer`,
      `topic`, `follow_up_idx` и `evaluation.score` от 0 до 5.
- [ ] Если оценщик запросил уточнение, в таблице есть записи с
      `follow_up_idx=1` (и максимум `2`), при этом `current_question_idx`
      остаётся индексом основного вопроса.
- [ ] После последнего вопроса `status=completed`, а `final_report` содержит
      пересчитанные `avg_score`, `total_answered`, `by_topic` и текстовые
      рекомендации.
- [ ] При `стоп`/`выход` отчёт всё равно сформирован и помечен как досрочный.
- [ ] `пауза` не завершает сессию: после повторного запуска вопроса она
      продолжается с того же места.
- [ ] После перезапуска ядра или сбоя HTTP сессия продолжается (или
      восстанавливается через `incomplete` → `resume`), а не начинается заново.
- [ ] В `data/sessions.db` есть строка `interview_sessions` с отчётом и
      снимки `checkpoints`/`writes` для `thread_id`.

Ограничение ручной проверки: `InterviewStateResponse` не отдаёт полные
`requirements`, `interview_plan` и `question_documents`, поэтому ноутбук
показывает итог ветки, но не различает источник вопросов `web` /
`requirements`. Для детального разбора этих полей нужен доступ к полному
состоянию из checkpointer или временный debug-вывод.

## Checkpointer, interrupt и продолжение интервью

Граф компилируется с `AsyncSqliteSaver` (`langgraph-checkpoint-sqlite`): после
каждого шага состояние сохраняется в ту же SQLite-БД `data/sessions.db`, что и
итоговые отчёты интервью (таблицы `checkpoints` и `writes`). БД создаётся
автоматически и в git не попадает.

HITL-ноды `hitl_feedback` и `interviewer` не читают stdin: они вызывают
`interrupt(payload)` и приостанавливают граф. Вопрос и индекс уже сохранены в
состоянии (у интервью — `last_question`, `current_question_idx`), а payload
доступен в `snapshot.interrupts[0].value`.

`thread_id` — ключ потока: для продолжения приостановленного интервью нужен тот
же `thread_id`, для нового интервью — новый. При продолжении не передавайте
`initial_state`, а используйте `Command(resume=answer)`:

```python
from langgraph.types import Command

from hr_mas.checkpoint import open_checkpointer
from hr_mas.graph import build_graph

async with open_checkpointer() as checkpointer:
    graph = build_graph(runtime, checkpointer)
    config = {"configurable": {"thread_id": "interview-1"}}

    # Первый запуск: граф остановится на первом вопросе.
    await graph.ainvoke(initial_state, config)
    snapshot = await graph.aget_state(config)
    question = snapshot.interrupts[0].value["question"]

    answer = input(f"{question}\n> ")
    final = await graph.ainvoke(Command(resume=answer), config)
```

Для нескольких вопросов удобен готовый цикл из `hr_mas.interaction`:

```python
from hr_mas.interaction import run_interactive

final = await run_interactive(graph, initial_state, config)
```

Он показывает вопрос из interrupt-payload, отвечает и продолжает граф через
`Command(resume=...)`; если поток уже стоит на паузе, повторный вызов с тем же
`initial_state` не начинает интервью заново. `scripts/run_demo.py` использует
этот цикл, `scripts/run_metrics.py` открывает checkpointer и передаёт `thread_id`
через `runner`.

## Особенности

- `scripts/*` добавляют `src/` в `sys.path`, поэтому `pyproject.toml` менять не
  нужно: проект запускается как набор скриптов, без установки пакета.
- `run_metrics` использует `asyncio.gather` + `Semaphore` (MCP-сессия привязана к
  event loop, потоки не подходят). Граф передаётся в метрики через
  `runner.bind_graph(graph)`.
- Перенесённая как есть особенность ноутбука (не исправлялась при переносе,
  кандидат на отдельный коммит): `vacancy_tools` дописывает `tool_trace` в
  список из state.

## Ограничения и TODO

### Что не успел сделать

1. **Ветка «помощь с резюме».** `RouterType.resume_assyst` и модель `UserProfile`
   — только заготовки. Агента, который разбирает резюме, сверяет его с
   требованиями вакансий и предлагает правки, нет; такие запросы тоже уходят
   в vacancy-агента.

### Известные ограничения

- **HITL в CLI-демо и метриках выключен**: в начальном состоянии
  `hitl_number = -1`, поэтому ветка `hitl_feedback` не срабатывает. В
  API-демо и ноутбуке `demo_interview` используется `hitl_number = 3`.
- **Tavily требует VPN, а GigaChat под VPN работает нестабильно** — подробнее
  в разделе «[Сеть и VPN](#сеть-и-vpn)». Без VPN веб-материалы для вопросов не
  загружаются, но интервью продолжает работать по требованиям.
- **У ветки мок-собеседования пока нет своего тест-сета и метрик качества**:
  `run_metrics` и таблицы в этом README относятся только к ветке аналитики.
- **Подсказки и off-topic не влияют на маршрут**: `needs_hint` и `is_off_topic`
  сохраняются в `AnswerEvaluation`, но `coach` их не использует; подсказка
  кандидату не показывается. Action `pause` зарезервирован, но `coach` его не
  выставляет.
- **`session_id` отчёта не равен `thread_id`**: `session_save` создаёт отдельный
  UUID и не возвращает его через HTTP API; связать строку `interview_sessions` с
  HTTP-сессией по ответу API нельзя.
- **Скринкаст** пока не записан — ссылка в разделе «Скринкаст» не вставлена.
