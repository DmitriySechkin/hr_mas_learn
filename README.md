# HR MAS — мультиагентный HR-ассистент

## О проекте

HR-ассистент на LangGraph: роутер определяет интент запроса, HITL-нода уточняет
формулировку, vacancy-агент отвечает по рынку труда через MCP-инструменты
SuperJob (поиск вакансий, статистика зарплат/городов/опыта, справочник отраслей),
а финальный ответ проверяет reviewer. Полезен HR-специалисту и рекрутеру — быстро
оценить зарплаты и спрос по региону и отрасли, — и соискателю: проверить
ожидания, сравнить вакансии и понять требования рынка перед откликом.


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
| Данные | ключ SuperJob `SUPERJOB_SECRET_KEY` ([api.superjob.ru](https://api.superjob.ru)) |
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
| `TAVILY_KEY_NEW` | да для `web_search` | — |
| `DEFAULT_MODEL` | нет | `gpt-5.1` |
| `LLM_TIMEOUT_SEC` | нет | `1800` |
| `LLM_CONNECT_TIMEOUT_SEC` | нет | `60` |
| `MCP_SERVER_HOST` | нет | `0.0.0.0` |
| `MCP_SERVER_PORT` | нет | `8801` |

Секретов в коде нет: ключи читаются только из окружения.

### Команды

Демо — поднимает MCP-сервер в отдельном процессе, собирает граф, задаёт запрос:

```bash
uv run python -m scripts.run_demo
# либо: uv run python scripts/run_demo.py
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

MCP-сервер можно поднять отдельно:

```bash
uv run python -m mcp_server.server
```

(streamable-http на `MCP_SERVER_PORT`, эндпоинт `/mcp`).

## Архитектура

### Агенты и узлы

| Узел | Роль | Модель | Файл |
| --- | --- | --- | --- |
| `router` | классифицирует интент (`analys` / `interview` / `resume_assyst` / `hitl`) и решает, нужно ли уточнение | `models["router"]` | `src/hr_mas/nodes/router.py` |
| `hitl_feedback` | задаёт уточняющий вопрос пользователю в консоли | без LLM | `src/hr_mas/nodes/hitl.py` |
| `vacancy_agent` | HR-аналитик: вызывает MCP-инструменты SuperJob и пишет ответ | `models["vacancy_agent"]` | `src/hr_mas/nodes/vacancy_agent.py` |
| `vacancy_tools` | исполняет `tool_calls` через MCP-клиент | без LLM | `src/hr_mas/nodes/vacancy_tools.py` |
| `reviewer` | критик: проверяет полноту и отсутствие технических деталей, выносит `agree` / `refuse` | `models["reviewer"]` | `src/hr_mas/nodes/reviewer.py` |

Итого в системе три LLM-агента (`router`, `vacancy_agent`, `reviewer`) и два
служебных узла (`hitl_feedback`, `vacancy_tools`).

### Архитектурные паттерны

| Паттерн | Где | Как работает |
| --- | --- | --- |
| **Router** (диспетчеризация по интенту) | `src/hr_mas/graph.py` — условное ребро после `router` | `router` возвращает `query_type` и `need_clarification`; граф решает, идти в `hitl_feedback` или сразу в `vacancy_agent` |
| **Tool-calling agent** (цикл «решение → tool → наблюдение») | `vacancy_agent` ↔ `vacancy_tools` | LLM сама выбирает инструменты; результат возвращается в диалог как `role="tool"`, цикл до 10 итераций (`MAX_ANALITYC_ITERATIONS`) |
| **Generator–Critic** (Reflexion: генерация → критика → доработка) | `vacancy_agent` → `reviewer` → `vacancy_agent` | `reviewer` выносит вердикт; при `refuse` агент переписывает ответ, `MAX_REVIEW_ROUNDS = 2` — одна попытка ревизии |
| **Human-in-the-loop** | узел `hitl_feedback` | уточняющий вопрос пользователю и возврат в `router` (в демо и метриках выключен, см. «Ограничения») |

### Протокол обмена (FIPA-ACL, `protocol=review`)

Взаимодействие агентов идёт не через общий `messages`, а через отдельную историю
`acl_history_review` — это протокол `review` на сообщениях FIPA-ACL:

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
router → (hitl_feedback → router) → vacancy_agent → [vacancy_tools → vacancy_agent]*
                                      ↑                         ↓
                                      └── вынужденный финальный проход без инструментов
                                                                ↓
                                                            reviewer → (vacancy_agent | END)
```

### Структура папок

```
hr_mas/
├── src/hr_mas/
│   ├── config.py           # .env, DEFAULT_MODEL, PRICING, адрес/порт MCP
│   ├── llm.py              # LlmResponse, compute_price, llm_call
│   ├── schemas.py          # доменные Pydantic-модели, RouterType, RouterFormat,
│   │                       # ReviewFormat
│   ├── state.py            # AgentState, add_reducer
│   ├── acl.py              # FIPA-ACL (protocol=review): сообщения, история
│   ├── evidence.py         # исходные данные инструментов для ревьюера
│   ├── limits.py           # MAX_ANALITYC_ITERATIONS, MAX_REVIEW_ROUNDS
│   ├── prompts.py          # router_prompt, vacancy_agent_prompt, reviewer_prompt
│   ├── runtime.py          # AppRuntime (singleton): MCP-процесс + клиент + tools
│   ├── graph.py            # build_graph(runtime) → CompiledGraph
│   ├── logging_config.py   # configure_logging(): логи INFO и выше в stderr
│   ├── nodes/              # router, hitl, vacancy_agent, vacancy_tools, reviewer
│   └── metrics/            # test_set, evaluator (judge), runner
├── mcp_server/
│   ├── server.py           # MCP-сервер: 7 инструментов SuperJob + web_search/web_extract (Tavily)
│   └── client.py           # MCPClient + конвертация тулов в OpenAI chat tools
├── scripts/
│   ├── run_demo.py         # один запрос через CLI
│   └── run_metrics.py      # тест-сет → DataFrame → data/*.json|csv
├── notebooks/
│   └── demo.ipynb          # демо: импорты из hr_mas, сохранение/загрузка прогона
├── tests/
│   ├── test_review_flow.py # ревью, лимиты, финальный проход, сверка зарплат
│   └── test_metrics_configs.py # группировка по reviewer и таблица README
└── data/
    └── runs/<дата_время>/  # сохранённые прогоны метрик (не коммитятся)
```

## Примеры

### Прогон, из которого взяты примеры

`data/runs/2026-12-21_00-14-08/` — 16 конфигураций моделей × 10 задач тест-сета
(`src/hr_mas/metrics/test_set.py`) = 160 строк, суммарно ≈ $2.86.

В папке: `metrics_report.json` (полные ответы, `models`, `judge_reasoning`),
`metrics_experiments.csv`, `metrics_summary.csv`, `metrics_by_category.csv`,
`run_meta.json`. Папка прогонов исключена из git: полные таблицы пересоздаются
ноутбуком (`notebooks/demo.ipynb`, разделы 5–6), числа ниже — из этого прогона.

Дальше `router` / `agent` / `reviewer` — модели соответствующих узлов,
«время» — полная задержка графа на задачу.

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
| Контролируемая генерация | **openai ≥ 2.54** (`beta.chat.completions.parse`) + **Pydantic ≥ 2.14** | structured output: `RouterFormat`, `ReviewFormat`, `JudgeFormat` |
| LLM | OpenAI-совместимый API (`litellm.standard-data.ru`): `gpt-5.1`, `gpt-5.2`, `gpt-4o`, `gpt-4o-mini` | все вызовы моделей; тарифы — `src/hr_mas/config.py::PRICING` |
| MCP | **mcp[cli] < 2**: `FastMCP`-сервер + `ClientSession` / `streamable_http` | 7 инструментов SuperJob + `web_search`/`web_extract` (Tavily), доступных LLM |
| Внешние данные | **SuperJob API 2.0** (`api.superjob.ru/2.0`) через **aiohttp** | вакансии, зарплаты, города, опыт, отрасли |
| Данные и отчёты | **pandas** | таблицы экспериментов, сводки, CSV |
| Конфигурация | **python-dotenv** | `.env` → `src/hr_mas/config.py` |
| Логирование | стандартный **logging** | INFO/ERROR в stderr, настройка в точке входа |
| Тесты | **unittest** | офлайн-проверки ревью и переходов графа |
| Ноутбуки | **ipykernel** / Jupyter | `notebooks/demo.ipynb` |
| Хранилище памяти | состояние LangGraph **в памяти процесса** (`AgentState.messages` с редьюсером `add_messages`, `acl_history_review`) | краткосрочная память в пределах одного запуска; внешней БД/векторного хранилища нет |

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

Все девять схем передаются в один вызов LLM, поэтому агент сам комбинирует
инструменты (например, `search_vacancies` → `salary_stats`).

## Checkpointer (снимки состояния графа)

Граф компилируется с `AsyncSqliteSaver` (`langgraph-checkpoint-sqlite`): после
каждого шага состояние сохраняется в ту же SQLite-БД `data/sessions.db`, что и
итоговые отчёты интервью (таблицы `checkpoints` и `writes`). БД создаётся
автоматически и в git не попадает. При вызове графа с checkpointer нужен
`thread_id`; каждый отдельный прогон должен получать свой:

```python
from hr_mas.checkpoint import open_checkpointer
from hr_mas.graph import build_graph

async with open_checkpointer() as checkpointer:
    graph = build_graph(runtime, checkpointer)
    final = await graph.ainvoke(
        initial_state,
        {"configurable": {"thread_id": "session-1"}},
    )
```

`scripts/run_demo.py` и `scripts/run_metrics.py` уже открывают checkpointer и
передают `thread_id`; в ноутбуке соединение с БД создаётся явно.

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

1. **Ветка «тренажёр собеседований» (mock interview).** В `RouterType` есть
   значение `interview`, в `schemas.py` заведены `InterviewPlan`, `Question`,
   `AnswerEvaluation`, но узла и агента в графе нет: после `router` граф всегда
   идёт в `vacancy_agent`, поэтому запрос на мок-собеседование обрабатывается
   как обычный вопрос по рынку труда. Не хватило: отдельного агента-интервьюера,
   генерации вопросов по навыкам вакансии, оценки ответов и цикла
   «вопрос → ответ → следующий вопрос».
2. **Ветка «помощь с резюме».** `RouterType.resume_assyst` и модель `UserProfile`
   — только заготовки. Агента, который разбирает резюме, сверяет его с
   требованиями вакансий и предлагает правки, нет; такие запросы тоже уходят
   в vacancy-агента.

### Известные ограничения

- **HITL выключен в демо и метриках**: в начальном состоянии `hitl_number = -1`,
  поэтому ветка `hitl_feedback` не срабатывает, хотя в графе она есть.
- **Скринкаст** пока не записан — ссылка в разделе «Скринкаст» не вставлена.
