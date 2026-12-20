"""FIPA-ACL-обмен для протокола ``review`` между vacancy_agent и reviewer.

Ревью идёт по отдельной истории — поле состояния ``acl_history_review``.
Основной ``acl_history`` (если он появится в графе) этим протоколом не
изменяется: у ревью собственный список сообщений.

Первым сообщением в истории лежит запрос пользователя (``sender="user"``),
далее — ответы аналитика (``request``), вердикты ревьюера (``agree`` /
``refuse``) и так далее по раундам.

Сообщение — ``FipaACLProtoMsg``::

    {
        "sender": "user" | "vacancy_agent" | "reviewer",
        "receiver": "vacancy_agent" | "reviewer",
        "performative": "inform" | "request" | "agree" | "refuse",
        "language": "ru",
        "ontology": "vacancies",
        "content": str,   # inform — запрос; request — ответ аналитика;
                          # refuse — текст с замечаниями; agree — текст одобрения
    }
"""

from typing import TypedDict

from langchain_core.messages import AIMessage, HumanMessage

REVIEW_PROTOCOL = "review"
REVIEW_ONTOLOGY = "vacancies"
REVIEW_LANGUAGE = "ru"
REVIEW_PERFORMATIVES = ("inform", "request", "agree", "refuse")

USER_NAME = "user"
VACANCY_AGENT_NAME = "vacancy_agent"
REVIEWER_NAME = "reviewer"


class FipaACLProtoMsg(TypedDict):
    """Структура FIPA-ACL-протокола."""

    sender: str
    receiver: str
    performative: str
    language: str
    ontology: str
    content: str


def build_acl_message(
    sender: str,
    receiver: str,
    performative: str,
    content: str,
    *,
    language: str = REVIEW_LANGUAGE,
    ontology: str = REVIEW_ONTOLOGY,
) -> FipaACLProtoMsg:
    """Собрать FIPA-ACL-сообщение протокола ``review``.

    Args:
        sender: отправитель (``user``, ``vacancy_agent`` или ``reviewer``).
        receiver: получатель (``vacancy_agent`` или ``reviewer``).
        performative: ``inform``, ``request``, ``agree`` или ``refuse``.
        content: текст запроса/ответа либо человекочитаемый вердикт.
        language: язык сообщения (по умолчанию ``ru``).
        ontology: онтология домена (по умолчанию ``vacancies``).

    Returns:
        Сообщение для ``acl_history_review``.

    Raises:
        ValueError: если ``performative`` не входит в протокол ``review``.
    """
    if performative not in REVIEW_PERFORMATIVES:
        raise ValueError(
            f"Недопустимый performative для protocol={REVIEW_PROTOCOL}: {performative!r}. "
            f"Ожидается одно из {REVIEW_PERFORMATIVES}."
        )
    return {
        "sender": sender,
        "receiver": receiver,
        "performative": performative,
        "language": language,
        "ontology": ontology,
        "content": content,
    }


def to_agent_messages(
    history: list[FipaACLProtoMsg] | None, *, include_user: bool = True
) -> list[AIMessage | HumanMessage]:
    """Собрать общий контекст общения из истории ревью.

    Каждое сообщение превращается в ``HumanMessage`` (пользователь) или
    ``AIMessage`` (агенты) с текстом ``"<sender>: <content>"`` и ``name``
    отправителя.

    Args:
        history: сообщения из ``acl_history_review``.
        include_user: включать ли сообщение пользователя (``sender="user"``).
            Аналитику оно не нужно: запрос уже есть в ``messages``.

    Returns:
        Список сообщений в порядке истории.
    """
    messages: list[AIMessage | HumanMessage] = []
    for message in history or []:
        sender = message["sender"]
        if not include_user and sender == USER_NAME:
            continue
        message_class = HumanMessage if sender == USER_NAME else AIMessage
        messages.append(
            message_class(
                content=f"{sender}: {message['content']}", name=sender
            )
        )
    return messages


def last_review_message(
    history: list[FipaACLProtoMsg] | None,
) -> FipaACLProtoMsg | None:
    """Вернуть последнее сообщение истории ревью (или ``None``)."""
    if not history:
        return None
    return history[-1]
