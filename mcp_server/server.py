"""MCP-сервер: API SuperJob и веб-поиск Tavily.

Требует ключи SUPERJOB_SECRET_KEY и TAVILY_KEY_NEW (переменные окружения,
файл .env).
"""

import asyncio
import logging
import os
import statistics
import time
import uuid
from collections import OrderedDict
from typing import Any, Literal, Optional
from dotenv import load_dotenv

load_dotenv()

import aiohttp
from mcp.server.fastmcp import FastMCP
from tavily import AsyncTavilyClient

logger = logging.getLogger(__name__)

BASE_URL = "https://api.superjob.ru/2.0/vacancies/"
CATALOGUES_URL = "https://api.superjob.ru/2.0/catalogues/"
RATE_LIMIT_PER_MIN = 120
REQUEST_TIMEOUT = 30
SEARCH_TTL_SEC = 1800
MAX_CACHED_SEARCHES = 100
TAVILY_TIMEOUT = 30
MAX_WEB_RESULTS = 20
MAX_EXTRACT_URLS = 20

mcp_server_host = os.environ.get("MCP_SERVER_HOST", "0.0.0.0")
mcp_server_port = int(os.environ.get("MCP_SERVER_PORT", "8801"))

mcp = FastMCP(
    "superjob", host=mcp_server_host, port=mcp_server_port, stateless_http=True
)

_searches: "OrderedDict[str, dict]" = OrderedDict()


def _search_get(search_id: str) -> dict:
    """Достать сохранённую выборку по search_id (с проверкой TTL и LRU-порядка)."""
    entry = _searches.get(search_id)
    if not entry:
        raise RuntimeError(
            f"search_id={search_id!r} не найден. Вызовите search_vacancies заново."
        )
    if time.monotonic() - entry["created_at"] > SEARCH_TTL_SEC:
        del _searches[search_id]
        raise RuntimeError(
            f"search_id={search_id!r} устарел (>{SEARCH_TTL_SEC // 60} мин). "
            "Вызовите search_vacancies заново."
        )
    _searches.move_to_end(search_id)
    return entry


def _search_put(vacancies: list[dict], params: dict) -> str:
    """Сохранить выборку и вернуть её search_id (вытесняет самые старые)."""
    search_id = uuid.uuid4().hex[:12]
    _searches[search_id] = {
        "vacancies": vacancies,
        "params": params,
        "created_at": time.monotonic(),
    }
    while len(_searches) > MAX_CACHED_SEARCHES:
        _searches.popitem(last=False)
    return search_id


_sem = asyncio.Semaphore(1)
_last_request_at = 0.0


async def _throttle() -> None:
    """Ограничить частоту обращений к API (RATE_LIMIT_PER_MIN)."""
    global _last_request_at
    async with _sem:
        min_interval = 60.0 / RATE_LIMIT_PER_MIN
        now = time.monotonic()
        wait = _last_request_at + min_interval - now
        if wait > 0:
            await asyncio.sleep(wait)
        _last_request_at = time.monotonic()


async def _request(params: dict[str, Any], url: str = BASE_URL) -> dict:
    """Выполнить GET-запрос к API SuperJob с ретраями.

    Args:
        params: query-параметры запроса.
        url: эндпоинт (вакансии или справочник категорий).

    Returns:
        JSON-ответ API.

    Raises:
        RuntimeError: если ключ не задан, API ответил 403/429 или запрос не удался.
    """
    api_key = os.environ.get("SUPERJOB_SECRET_KEY")
    if not api_key:
        raise RuntimeError(
            "SUPERJOB_SECRET_KEY не задан"
        )

    headers = {"X-Api-App-Id": api_key}
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            if attempt == 0:
                await _throttle()
            timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.get(url, params=params, headers=headers) as resp:
                    if resp.status == 429:
                        if attempt == 2:
                            raise RuntimeError("429 на последней попытке")
                        wait = min(5 * (2 ** attempt), 15)
                        logger.warning("429, ждём %ds", wait)
                        await asyncio.sleep(wait)
                        continue
                    if resp.status == 403:
                        body = await resp.text()
                        raise RuntimeError(
                            f"403 Forbidden — проверьте SUPERJOB_SECRET_KEY: {body[:200]}"
                        )
                    resp.raise_for_status()
                    data = await resp.json()
                    return data
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            last_error = exc
            logger.warning("Ошибка (attempt %d): %s", attempt + 1, exc)
            if attempt < 2:
                await asyncio.sleep(2 ** attempt)

    raise RuntimeError(f"Не удалось выполнить запрос: {last_error}")


def _t(field: Any) -> Optional[str]:
    """Название справочного поля (None для пустого словаря/id=0)."""
    if not isinstance(field, dict):
        return None
    if field.get("id") == 0:
        return None
    return field.get("title")


def _salary(v: dict) -> dict:
    """Нормализовать блок зарплаты вакансии."""
    smin = v.get("payment_from") or 0
    smax = v.get("payment_to") or 0
    if smin <= 0 and smax <= 0:
        return {"agreement": True, "currency": v.get("currency")}
    return {
        "from": smin or None,
        "to": smax or None,
        "currency": v.get("currency"),
        "agreement": bool(v.get("agreement")),
    }


def _combine_description(v: dict) -> Optional[str]:
    """Склеить текстовые блоки описания вакансии."""
    parts = [
        v.get(f).strip() for f in ("work", "candidat", "compensation") if v.get(f)
    ]
    return "\n\n".join(parts) if parts else None


def _project_full(v: dict) -> dict:
    """Полная проекция — для кэша и агрегаторов."""
    return {
        "id": v.get("id"),
        "title": v.get("profession"),
        "company": v.get("firm_name"),
        "town": _t(v.get("town")),
        "address": v.get("address"),
        "salary": _salary(v),
        "experience": _t(v.get("experience")),
        "education": _t(v.get("education")),
        "type_of_work": _t(v.get("type_of_work")),
        "place_of_work": _t(v.get("place_of_work")),
        "date_published": v.get("date_published"),
        "description": _combine_description(v),
        "link": v.get("link"),
    }


def _project_short(full_v: dict) -> dict:
    """Краткая проекция — из уже спроецированной полной (не из сырого API)."""
    short = dict(full_v)
    desc = short.pop("description", None)
    short["preview"] = (desc[:200] + "...") if desc and len(desc) > 200 else desc
    return short


@mcp.tool()
async def search_vacancies(
    keyword: Optional[str] = None,
    town: Optional[str | int] = None,
    town_ids: Optional[list[int]] = None,
    date_published_from: Optional[int] = None,
    date_published_to: Optional[int] = None,
    period: Optional[int] = None,
    payment_from: Optional[int] = None,
    payment_to: Optional[int] = None,
    type_of_work: Optional[int] = None,
    age: Optional[int] = None,
    gender: Optional[int] = None,
    education: Optional[int] = None,
    experience: Optional[int] = None,
    no_agreement: Optional[bool] = None,
    catalogue_id: Optional[int] = None,
    catalogue_ids: Optional[list[int]] = None,
    limit: int = 20,
) -> dict[str, Any]:
    """Поиск вакансий на SuperJob. Всегда сортирует новые сверху (sort_new=1).

    Возвращает search_id — используй его в агрегаторах (salary_stats, city_stats,
    experience_stats, profession_stats) и в get_vacancy_details через id.

    Args:
        keyword: поисковый запрос ("Python разработчик").
        town: город — название или ID ("Москва", 4). Москва=4, СПб=14.
        town_ids: список ID городов (альтернатива town).
        date_published_from: unixtime — от какой даты.
        date_published_to: unixtime — до какой даты.
        period: 1=сутки, 3=3дня, 7=неделя, 0=всё время.
        payment_from: зарплата от (руб.).
        payment_to: зарплата до (руб.).
        type_of_work: 6=полный день, 10=неполный, 12=сменный, 13=частичная,
            7=временная, 9=вахта.
        age: возраст соискателя.
        gender: 0=любой, 2=мужской, 3=женский.
        education: 2=высшее, 3=неполное высшее, 4=средне-специальное,
            5=среднее, 6=учащийся.
        experience: 1=без опыта, 2=от 1 года, 3=от 3 лет, 4=от 6 лет.
        limit: сколько всего вакансий (1-300). Разбивается на страницы по 100.
        no_agreement: обязательно указывай 1, если нужна информация по зарплатам в выборке
        catalogue_id: ID категории (key из get_catalogues) — фильтр по одной отрасли.
        catalogue_ids: список ID категорий — фильтр по нескольким отраслям.

    Returns:
        dict: search_id, total, count, has_more, vacancies[] (краткая проекция).
    """
    limit = max(1, min(int(limit), 300))
    page_size = 100
    n_pages = (limit + page_size - 1) // page_size

    base_params: dict[str, Any] = {"sort_new": 1}
    if keyword:
        base_params["keyword"] = keyword
    if town is not None:
        base_params["town"] = town
    if town_ids:
        for i, tid in enumerate(town_ids):
            base_params[f"t[{i}]"] = int(tid)
    if date_published_from is not None:
        base_params["date_published_from"] = int(date_published_from)
    if date_published_to is not None:
        base_params["date_published_to"] = int(date_published_to)
    if period is not None:
        base_params["period"] = int(period)
    if payment_from is not None:
        base_params["payment_from"] = int(payment_from)
    if payment_to is not None:
        base_params["payment_to"] = int(payment_to)
    if type_of_work is not None:
        base_params["type_of_work"] = int(type_of_work)
    if age is not None:
        base_params["age"] = int(age)
    if gender is not None:
        base_params["gender"] = int(gender)
    if education is not None:
        base_params["education"] = int(education)
    if experience is not None:
        base_params["experience"] = int(experience)
    if no_agreement is not None:
        base_params["no_agreement"] = int(no_agreement)
    if catalogue_id is not None:
        base_params["catalogues"] = int(catalogue_id)
    if catalogue_ids:
        base_params["catalogues"] = ",".join(str(int(x)) for x in catalogue_ids)

    all_vacancies: list[dict] = []
    total = 0
    has_more = False
    fetched_pages = 0

    for page in range(n_pages):
        count = min(page_size, limit - page * page_size)
        params = dict(base_params, count=count, page=page)
        data = await _request(params)
        if page == 0:
            total = data.get("total") or 0
        objects = data.get("objects") or []
        fetched_pages += 1
        if not objects:
            break
        for v in objects:
            all_vacancies.append(_project_full(v))
        has_more = bool(data.get("more"))
        if not has_more:
            break

    search_id = _search_put(all_vacancies, base_params)

    return {
        "search_id": search_id,
        "total": total,
        "count": len(all_vacancies),
        "pages_fetched": fetched_pages,
        "has_more": has_more,
        "vacancies": [_project_short(v) for v in all_vacancies],
    }


@mcp.tool()
async def salary_stats(search_id: str) -> dict[str, Any]:
    """Статистика зарплат по выборке search_id.

    Считает медиану, min, max, разбивку по опыту. Вакансии без указанной
    зарплаты (payment_from=payment_to=0) не учитываются.

    Args:
        search_id: ID выборки (из search_vacancies).

    Returns:
        dict: sample_size, salary_min, salary_median, salary_max,
        by_experience{exp_title: {count, salary_median}}.
    """
    entry = _search_get(search_id)
    salaries: list[int] = []
    by_exp: dict[str, list[int]] = {}

    for v in entry["vacancies"]:
        s = v.get("salary") or {}
        vals = [x for x in (s.get("from"), s.get("to")) if x and x > 0]
        if not vals:
            continue
        avg = int(sum(vals) / len(vals))
        salaries.append(avg)
        exp = v.get("experience") or "не указано"
        by_exp.setdefault(exp, []).append(avg)

    return {
        "sample_size": len(salaries),
        "salary_min": min(salaries) if salaries else None,
        "salary_median": int(statistics.median(salaries)) if salaries else None,
        "salary_max": max(salaries) if salaries else None,
        "by_experience": {
            exp: {"count": len(vals), "salary_median": int(statistics.median(vals))}
            for exp, vals in by_exp.items()
        },
    }


@mcp.tool()
async def city_stats(search_id: str, top: int = 10) -> dict[str, Any]:
    """Распределение вакансий по городам.

    Args:
        search_id: ID выборки.
        top: сколько городов вернуть (по умолчанию 10).

    Returns:
        dict: total_cities, top_cities[{town, count}], other_count.
    """
    entry = _search_get(search_id)
    counts: dict[str, int] = {}
    for v in entry["vacancies"]:
        town = v.get("town") or "не указано"
        counts[town] = counts.get(town, 0) + 1

    sorted_items = sorted(counts.items(), key=lambda x: -x[1])
    top_items = sorted_items[:top]
    other = sum(c for _, c in sorted_items[top:])

    return {
        "total_cities": len(counts),
        "top_cities": [{"town": t, "count": c} for t, c in top_items],
        "other_count": other,
    }


@mcp.tool()
async def experience_stats(search_id: str) -> dict[str, Any]:
    """Распределение вакансий по опыту работы.

    Args:
        search_id: ID выборки.

    Returns:
        dict: by_experience[{experience, count}].
    """
    entry = _search_get(search_id)
    counts: dict[str, int] = {}
    for v in entry["vacancies"]:
        exp = v.get("experience") or "не указано"
        counts[exp] = counts.get(exp, 0) + 1

    return {
        "by_experience": [
            {"experience": e, "count": c}
            for e, c in sorted(counts.items(), key=lambda x: -x[1])
        ]
    }


@mcp.tool()
async def profession_stats(search_id: str, top: int = 10) -> dict[str, Any]:
    """Топ профессий/должностей в выборке.

    Args:
        search_id: ID выборки.
        top: сколько вернуть (по умолчанию 10).

    Returns:
        dict: total_professions, top_professions[{title, count}].
    """
    entry = _search_get(search_id)
    counts: dict[str, int] = {}
    for v in entry["vacancies"]:
        title = v.get("title") or "не указано"
        counts[title] = counts.get(title, 0) + 1

    return {
        "total_professions": len(counts),
        "top_professions": [
            {"title": t, "count": c}
            for t, c in sorted(counts.items(), key=lambda x: -x[1])[:top]
        ],
    }


@mcp.tool()
async def get_vacancy_details(vacancy_id: int) -> dict[str, Any]:
    """Полное описание конкретной вакансии по её ID.

    Сначала ищет в кэше выборок (без HTTP). Если не находит — запрашивает API.

    Args:
        vacancy_id: ID вакансии.

    Returns:
        полная проекция вакансии, включая description.
    """
    # 1) ищем в кэше
    for entry in _searches.values():
        for v in entry["vacancies"]:
            if v.get("id") == vacancy_id:
                return v
    # 2) не нашли — идём в API
    data = await _request({"id_vacancy": int(vacancy_id)})
    objects = data.get("objects") or []
    if not objects:
        raise RuntimeError(f"Вакансия {vacancy_id} не найдена")
    return _project_full(objects[0])


@mcp.tool()
async def get_catalogues(search: Optional[str] = None) -> dict[str, Any]:
    """Справочник категорий (отраслей) SuperJob.

    Используй, когда пользователь упоминает категорию/отрасль
    («IT», «медицина», «продажи», «строительство» и т.п.) —
    сначала вызови этот тул, найди подходящий key, затем передай
    его в search_vacancies как catalogue_id. Вызывай для получения id категорий и отраслей.

    Args:
        search: подстрока для фильтрации по названию категории
            (регистронезависимо). Если None — вернуть все категории.

    Returns:
        dict: total, catalogues[{key, title, positions[{key, title}]}].
    """
    data = await _request({}, url=CATALOGUES_URL)

    catalogues = []
    for cat in data or []:
        title = cat.get("title") or cat.get("title_rus") or ""
        positions_all = cat.get("positions") or []

        if search:
            s = search.lower()
            positions = [
                {"key": p.get("key"), "title": p.get("title")}
                for p in positions_all
                if s in (p.get("title") or "").lower()
            ]
            if s not in title.lower() and not positions:
                continue
            # если название категории совпало — вернуть все позиции
            if s in title.lower():
                positions = [
                    {"key": p.get("key"), "title": p.get("title")}
                    for p in positions_all
                ]
            catalogues.append(
                {"key": cat.get("key"), "title": title, "positions": positions}
            )
        else:
            positions = [
                {"key": p.get("key"), "title": p.get("title")}
                for p in positions_all
            ]
            catalogues.append(
                {"key": cat.get("key"), "title": title, "positions": positions}
            )

    return {"total": len(catalogues), "catalogues": catalogues}


_tavily_client: AsyncTavilyClient | None = None
_tavily_client_key: str | None = None


async def _get_tavily_client(api_key: str) -> AsyncTavilyClient:
    """Вернуть переиспользуемый клиент Tavily.

    Клиент создаётся один раз на время жизни MCP-сервера и пересоздаётся
    только при смене ключа.
    """
    global _tavily_client, _tavily_client_key
    if _tavily_client is not None and _tavily_client_key == api_key:
        return _tavily_client

    previous_client = _tavily_client
    _tavily_client = AsyncTavilyClient(api_key=api_key)
    _tavily_client_key = api_key

    if previous_client is not None:
        try:
            await previous_client.close()
        except Exception:
            logger.warning("Не удалось закрыть старый клиент Tavily", exc_info=True)

    return _tavily_client


@mcp.tool()
async def web_search(
    query: str,
    max_results: int = 5,
    search_depth: Literal["basic", "advanced"] = "advanced",
    topic: Literal["general", "news", "finance"] = "general",
    include_domains: Optional[list[str]] = None,
    exclude_domains: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Поиск актуальной информации в интернете через Tavily.

    Используй, когда нужны свежие данные, которых нет в базе знаний:
    требования к вакансиям, вопросы для собеседования, новости технологий.
    Для детального контента найденных страниц передай их url в web_extract.

    Args:
        query: поисковый запрос.
        max_results: сколько результатов вернуть (1-20).
        search_depth: "basic" — быстрее, "advanced" — качественнее и подробнее.
        topic: тематика поиска.
        include_domains: искать только на этих доменах.
        exclude_domains: исключить эти домены.

    Returns:
        dict: query, total, results[{title, url, content, score}].
    """
    api_key = os.environ.get("TAVILY_KEY_NEW") or os.environ.get("TAVILY_API_KEY")
    if not api_key:
        raise RuntimeError("TAVILY_KEY_NEW не задан")

    max_results = max(1, min(int(max_results), MAX_WEB_RESULTS))
    client = await _get_tavily_client(api_key)
    try:
        response = await client.search(
            query=query,
            max_results=max_results,
            search_depth=search_depth,
            topic=topic,
            include_raw_content=False,
            include_answer=False,
            timeout=TAVILY_TIMEOUT,
            **({"include_domains": include_domains} if include_domains else {}),
            **({"exclude_domains": exclude_domains} if exclude_domains else {}),
        )
    except Exception as exc:
        detail = str(exc).strip() or type(exc).__name__
        raise RuntimeError(
            f"Ошибка Tavily web_search ({detail}). "
            "Проверьте ключ TAVILY_KEY_NEW и доступ к api.tavily.com."
        ) from exc

    results = []
    seen_content = set()
    for item in response.get("results") or []:
        content = (item.get("content") or "").strip()
        if not content:
            continue
        normalized = " ".join(content.split()).casefold()
        if normalized in seen_content:
            continue
        seen_content.add(normalized)
        results.append(
            {
                "title": item.get("title") or "",
                "url": item.get("url") or "",
                "content": content,
                "score": item.get("score"),
            }
        )

    return {
        "query": query,
        "total": len(results),
        "results": results,
    }


@mcp.tool()
async def web_extract(
    urls: list[str],
    extract_depth: Literal["basic", "advanced"] = "advanced",
    format: Literal["markdown", "text"] = "markdown",
) -> dict[str, Any]:
    """Извлечь детальный контент страниц по URL через Tavily extract.

    Используй после web_search, чтобы получить полный текст выбранных
    страниц, а не только краткие сниппеты.

    Args:
        urls: список URL страниц (до 20 за один вызов).
        extract_depth: "basic" — быстрее, "advanced" — полнее.
        format: формат контента — markdown или text.

    Returns:
        dict: total, results[{url, title, content}], failed_results.
    """
    api_key = os.environ.get("TAVILY_KEY_NEW") or os.environ.get("TAVILY_API_KEY")
    if not api_key:
        raise RuntimeError("TAVILY_KEY_NEW не задан")

    urls = [url for url in (urls or []) if url][:MAX_EXTRACT_URLS]
    if not urls:
        raise RuntimeError("Не переданы URL для web_extract")

    client = await _get_tavily_client(api_key)
    try:
        response = await client.extract(
            urls=urls,
            extract_depth=extract_depth,
            format=format,
            timeout=TAVILY_TIMEOUT,
        )
    except Exception as exc:
        detail = str(exc).strip() or type(exc).__name__
        raise RuntimeError(
            f"Ошибка Tavily web_extract ({detail}). "
            "Проверьте ключ TAVILY_KEY_NEW и доступ к api.tavily.com."
        ) from exc

    results = []
    for item in response.get("results") or []:
        content = (item.get("raw_content") or item.get("content") or "").strip()
        if not content:
            continue
        results.append(
            {
                "url": item.get("url") or "",
                "title": item.get("title") or "",
                "content": content,
            }
        )

    return {
        "total": len(results),
        "results": results,
        "failed_results": response.get("failed_results") or [],
    }


def run_server() -> None:
    """Запустить MCP-сервер (streamable-http) в текущем процессе."""
    mcp.run(transport="streamable-http")


if __name__ == "__main__":
    run_server()
