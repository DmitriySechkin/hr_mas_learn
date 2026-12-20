"""Настройка логирования приложения.

Модули пишут в лог через ``logging.getLogger(__name__)``, а конфигурация
вывода включается в точках входа (CLI-скрипты, ноутбуки) вызовом
``configure_logging()``.
"""

import logging

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def configure_logging(level: int = logging.INFO) -> None:
    """Включить вывод логов в stderr.

    По умолчанию выводятся сообщения уровня INFO и выше. Повторный вызов
    безопасен: существующие обработчики не дублируются.

    Args:
        level: минимальный уровень логирования.
    """
    logging.basicConfig(level=level, format=LOG_FORMAT)
    logging.getLogger().setLevel(level)
