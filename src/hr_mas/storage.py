"""Общие пути SQLite-хранилища проекта.

Одна и та же БД используется для снимков состояний графа (checkpointer)
и для сохранённых итоговых отчётов интервью.
"""

from pathlib import Path

SESSIONS_DB_PATH = Path("data/sessions.db")
