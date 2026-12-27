"""Локальный рендер графов Mermaid в PNG.

``graph.get_graph().draw_mermaid_png()`` из LangChain по умолчанию отправляет
схему во внешний сервис https://mermaid.ink. При нестабильном соединении это
падает с таймаутом SSL-рукопожатия. Здесь схема рендерится локально:

* mermaid.min.js один раз скачивается с CDN jsDelivr и кешируется в ``.cache/mermaid``;
* установленный Chrome или Edge в headless-режиме превращает схему в PNG.

Внешний сервис не используется. Нужен только браузер и доступ в интернет при
первом запуске (для загрузки mermaid.min.js).

Пример::

    from hr_mas.mermaid import render_graph_png

    display(Image(render_graph_png(graph)))
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / ".cache" / "mermaid"
MERMAID_JS_PATH = CACHE_DIR / "mermaid.min.js"
MERMAID_JS_URL = "https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.min.js"

_BROWSER_CANDIDATES = (
    # Явно заданный браузер имеет приоритет.
    os.environ.get("MERMAID_BROWSER", ""),
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
)

_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<style>
  html, body {{ margin: 0; padding: 0; background: #ffffff; }}
  #graph {{ display: inline-block; }}
  #graph svg {{ display: block; max-width: none !important; }}
</style>
<script src="{mermaid_js_uri}"></script>
</head>
<body>
<div id="graph"></div>
<script>
  const graphSource = {syntax_json};
  (async () => {{
    try {{
      mermaid.initialize({{ startOnLoad: false, theme: "default", securityLevel: "strict" }});
      const {{ svg }} = await mermaid.render("mermaid-graph", graphSource);
      const host = document.getElementById("graph");
      host.innerHTML = svg;
      const el = host.querySelector("svg");
      // Берём «естественные» размеры схемы из viewBox, чтобы граф не сжимался
      // до ширины контейнера (иначе широкие графы становятся нечитаемыми).
      const vb = el.viewBox ? el.viewBox.baseVal : null;
      const rect = el.getBoundingClientRect();
      const w = Math.max(1, Math.ceil(vb && vb.width ? vb.width : rect.width));
      const h = Math.max(1, Math.ceil(vb && vb.height ? vb.height : rect.height));
      el.setAttribute("width", w);
      el.setAttribute("height", h);
      el.style.maxWidth = "none";
      document.title = w + "x" + h;
    }} catch (err) {{
      const message = err && err.message ? err.message : String(err);
      document.title = "ERR:" + message;
      document.body.innerHTML = "<pre></pre>";
      document.querySelector("pre").textContent = err && err.stack ? err.stack : message;
    }}
  }})();
</script>
</body>
</html>
"""


def find_browser() -> Path:
    """Возвращает путь к Chrome/Edge, который можно запустить в headless-режиме."""
    for raw in _BROWSER_CANDIDATES:
        if not raw:
            continue
        path = Path(raw)
        if path.is_file():
            return path
    msg = (
        "Не найден Chrome/Edge для локального рендера Mermaid. "
        "Укажите путь к браузеру в переменной окружения MERMAID_BROWSER."
    )
    raise FileNotFoundError(msg)


def ensure_mermaid_js(force: bool = False) -> Path:
    """Скачивает mermaid.min.js в кеш (один раз) и возвращает путь к файлу."""
    if not force and MERMAID_JS_PATH.is_file() and MERMAID_JS_PATH.stat().st_size > 100_000:
        return MERMAID_JS_PATH

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        MERMAID_JS_URL,
        headers={"User-Agent": "Mozilla/5.0 (hr_mas mermaid renderer)"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
        data = response.read()
    if len(data) < 100_000:
        msg = f"jsDelivr вернул подозрительно маленький mermaid.min.js ({len(data)} байт)."
        raise RuntimeError(msg)

    tmp_path = MERMAID_JS_PATH.with_suffix(".js.tmp")
    tmp_path.write_bytes(data)
    tmp_path.replace(MERMAID_JS_PATH)
    return MERMAID_JS_PATH


def _run_browser(browser: Path, args: list[str], timeout: float) -> subprocess.CompletedProcess[bytes]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    profile_dir = Path(tempfile.mkdtemp(prefix="profile_", dir=CACHE_DIR))
    command = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-first-run",
        "--no-default-browser-check",
        "--hide-scrollbars",
        f"--user-data-dir={profile_dir}",
        *args,
    ]
    try:
        return subprocess.run(
            command,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        msg = f"Браузер не отрисовал Mermaid за {timeout:.0f} с."
        raise RuntimeError(msg) from exc
    finally:
        # Профиль временный, после процесса его можно удалить.
        shutil.rmtree(profile_dir, ignore_errors=True)


def render_mermaid_png(
    mermaid_syntax: str,
    output_file_path: str | Path | None = None,
    *,
    timeout: float = 90.0,
    device_scale_factor: int = 2,
) -> bytes:
    """Рендерит Mermaid-схему в PNG локально, через headless Chrome/Edge."""
    browser = find_browser()
    ensure_mermaid_js()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    syntax_json = json.dumps(mermaid_syntax).replace("</", "<\\/")
    html = _HTML_TEMPLATE.format(
        syntax_json=syntax_json,
        mermaid_js_uri=MERMAID_JS_PATH.resolve().as_uri(),
    )

    with tempfile.TemporaryDirectory(prefix="render_", dir=CACHE_DIR) as tmp_dir:
        html_path = Path(tmp_dir) / "render.html"
        html_path.write_text(html, encoding="utf-8")
        page_url = html_path.as_uri()

        # Проход 1: даём Mermaid отрисоваться и узнаём размеры SVG из <title>.
        dump = _run_browser(
            browser,
            ["--virtual-time-budget=15000", "--dump-dom", page_url],
            timeout,
        )
        dom = dump.stdout.decode("utf-8", errors="replace")
        match = re.search(r"<title>([^<]*)</title>", dom)
        title = match.group(1).strip() if match else ""
        if title.startswith("ERR:"):
            msg = f"Mermaid не смог разобрать схему: {title[4:]}"
            raise RuntimeError(msg)
        size_match = re.fullmatch(r"(\d+)x(\d+)", title)
        if not size_match:
            stderr = dump.stderr.decode("utf-8", errors="replace")[-1000:]
            msg = f"Не удалось определить размеры графа (title={title!r}). Вывод браузера:\n{stderr}"
            raise RuntimeError(msg)
        width, height = int(size_match.group(1)), int(size_match.group(2))

        # Проход 2: скриншот окна ровно по размеру графа.
        png_path = Path(tmp_dir) / "graph.png"
        shot = _run_browser(
            browser,
            [
                "--virtual-time-budget=15000",
                f"--window-size={width},{height}",
                f"--force-device-scale-factor={device_scale_factor}",
                f"--screenshot={png_path}",
                page_url,
            ],
            timeout,
        )
        if not png_path.is_file():
            stderr = shot.stderr.decode("utf-8", errors="replace")[-1000:]
            msg = f"Браузер не сохранил скриншот графа. Вывод браузера:\n{stderr}"
            raise RuntimeError(msg)
        png_bytes = png_path.read_bytes()

    if output_file_path is not None:
        Path(output_file_path).write_bytes(png_bytes)
    return png_bytes


def render_graph_png(
    graph: Any,
    output_file_path: str | Path | None = None,
) -> bytes:
    """Рендерит скомпилированный LangGraph-граф в PNG без mermaid.ink.

    Аргумент ``graph`` — результат ``builder.compile()``; метод
    ``get_graph().draw_mermaid()`` даёт Mermaid-схему, которую и рисуем локально.
    """
    mermaid_syntax = graph.get_graph().draw_mermaid()
    return render_mermaid_png(mermaid_syntax, output_file_path=output_file_path)
