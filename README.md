# HR MAS — мультиагентный HR-ассистент

HR-ассистент на LangGraph: роутер определяет интент запроса, HITL-нода уточняет
формулировку, vacancy-агент отвечает по рынку труда через MCP-инструменты
SuperJob (поиск вакансий, статистика зарплат/городов/опыта, справочник отраслей).
Финальный ответ агента проверяет reviewer (полнота + отсутствие технических
деталей) — обмен идёт по FIPA-ACL-протоколу `review`.

Источник кода — `notebooks/MAS_2.ipynb`; здесь он разложен по пакетам, логика
нод, промпты и сигнатуры сохранены как в ноутбуке. Ревью добавлено сверх
ноутбука отдельной задачей.

## Структура

```
hr_mas/
├── src/hr_mas/
│   ├── config.py           # .env, DEFAULT_MODEL, PRICING, адрес/порт MCP
│   ├── llm.py              # LlmResponse, compute_price, llm_call
│   ├── schemas.py          # доменные Pydantic-модели, RouterType, RouterFormat,
│   │                       # ReviewFormat
│   ├── state.py            # AgentState, add_reducer
│   ├── acl.py              # FIPA-ACL (protocol=review): сообщения, история
│   ├── prompts.py          # router_prompt, vacancy_agent_prompt, reviewer_prompt
│   ├── runtime.py          # AppRuntime (singleton): MCP-процесс + клиент + tools
│   ├── graph.py            # build_graph(runtime) → CompiledGraph
│   ├── logging_config.py   # configure_logging(): логи INFO и выше в stderr
│   ├── nodes/              # router, hitl, vacancy_agent, vacancy_tools, reviewer
│   └── metrics/            # test_set, evaluator (judge), runner
├── mcp_server/
│   ├── server.py           # MCP-сервер SuperJob (7 инструментов)
│   └── client.py           # MCPClient + конвертация тулов в OpenAI chat tools
├── scripts/
│   ├── run_demo.py         # один запрос через CLI
│   └── run_metrics.py      # тест-сет → DataFrame → data/*.json|csv
├── notebooks/
│   ├── MAS_2.ipynb         # исходник (не изменяется)
│   └── demo.ipynb          # тонкое демо: только импорты из hr_mas
├── tests/
│   └── test_review_flow.py # офлайн-проверки ревью (без сети и LLM)
└── data/                   # отчёты метрик (не коммитятся)
```

## Установка

```bash
uv sync
cp .env.example .env   # и заполнить ключи
```

Переменные окружения (`.env`):

| Переменная | Обязательна | По умолчанию |
| --- | --- | --- |
| `OPENAI_API_KEY` | да | — |
| `OPENAI_BASE_URL` | нет | `https://litellm.standard-data.ru/v1` |
| `SUPERJOB_SECRET_KEY` | да | — |
| `DEFAULT_MODEL` | нет | `gpt-5.1` |
| `MCP_SERVER_HOST` | нет | `0.0.0.0` |
| `MCP_SERVER_PORT` | нет | `8801` |

Секретов в коде нет: ключи читаются только из окружения.

## Запуск

Демо (запускает MCP-сервер в отдельном процессе, собирает граф, задаёт запрос):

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
`data/metrics_summary.csv`. Сводка и разбивка по категориям попадают в лог (stderr).

Ноутбук: `notebooks/demo.ipynb` — те же шаги, только импорты из `hr_mas`.

## Ревью ответа (FIPA-ACL, protocol=review)

Схема графа:
`router → (hitl_feedback → router) → vacancy_agent → [vacancy_tools → vacancy_agent]* → reviewer → (vacancy_agent | END)`.

Первым сообщением в `acl_history_review` лежит запрос пользователя
(`sender="user"`, `performative="inform"`), дальше — ответ аналитика (`request`),
вердикт ревьюера (`agree` / `refuse`) и так далее по раундам.

- `vacancy_agent` даёт финальный ответ (без `tool_calls`) и отправляет
  reviewer-у `request` с полным текстом ответа.
- `reviewer` получает **всю** историю общения (включая сообщение
  пользователя) в виде `HumanMessage` для пользователя и `AIMessage` для
  агентов, с текстом `«sender: content»`, и проверяет последний ответ аналитика. Решение о полноте и
  технических деталях принимает только LLM — регулярных выражений в ревьюере нет.
- `refuse.content` — человекочитаемый текст с замечаниями (`Замечания:`) и
  предложениями (`Что исправить:`), `agree.content` — текст одобрения.
  JSON в `content` не используется.
- После `refuse` агент на повторном входе получает историю ревью в диалоге
  (после `messages`, без дублирования пользовательского запроса) и переписывает
  ответ, затем отправляет новый `request`.
- `should_review_continue` смотрит на `performative` последнего сообщения:
  `agree` → END; `refuse` и `review_round < MAX_REVIEW_ROUNDS` → `vacancy_agent`;
  `refuse` и раунды исчерпаны → END (ответ принимается как есть).
  `MAX_REVIEW_ROUNDS = 2` — одна попытка ревизии.

Обмен идёт только через `acl_history_review` (поля `acl_history_review`,
`review_round`, `review_verdict` в `AgentState`); `messages` и тулы ревью не
затрагивает. Сообщение — `FipaACLProtoMsg(TypedDict)`:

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

Итоговый диалог ревьюера:
`SystemMessage(reviewer_prompt)` + `HumanMessage("user: …")`, `AIMessage("vacancy_agent: …")`, …
Итоговый диалог аналитика:
`SystemMessage(vacancy_agent_prompt [+ инструкция на ревизию])` + `messages` + история ревью без `user`.

Проверки ревью (офлайн, LLM-вызовы подменены):

```bash
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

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
`get_vacancy_details`, `get_catalogues`.

Сервер можно поднять отдельно: `uv run python -m mcp_server.server`
(streamable-http на `MCP_SERVER_PORT`, эндпоинт `/mcp`).

## Особенности

- `scripts/*` добавляют `src/` в `sys.path`, поэтому `pyproject.toml` менять не
  нужно: проект запускается как набор скриптов, без установки пакета.
- `run_metrics` использует `asyncio.gather` + `Semaphore` (MCP-сессия привязана к
  event loop, потоки не подходят). Граф передаётся в метрики через
  `runner.bind_graph(graph)`.
- Перенесённая как есть особенность ноутбука (не исправлялась при переносе,
  кандидат на отдельный коммит): `vacancy_tools` дописывает `tool_trace` в
  список из state.
