"""Обёртка над OpenAI-совместимым API: ответ LLM, расчёт стоимости, вызов модели."""

import time
from typing import Any

from openai import OpenAI, Timeout
from pydantic import BaseModel

from hr_mas.config import (
    DEFAULT_MODEL,
    LLM_CONNECT_TIMEOUT_SEC,
    LLM_TIMEOUT_SEC,
    PRICING,
)


class LlmResponse(BaseModel):
    """Нормализованный ответ LLM: содержимое, тайминг, токены и цена."""

    response: Any
    elapsed_ms: int
    input_tokens: Any
    output_tokens: Any
    price: float


def compute_price(
    pricing: dict, model: str, input_tokens: int, output_tokens: int
) -> float:
    """Посчитать стоимость вызова в USD по тарифу модели.

    Args:
        pricing: тарифы ``{model: {"input_price": ..., "output_price": ...}}``.
        model: имя модели.
        input_tokens: количество входных токенов.
        output_tokens: количество выходных токенов.

    Returns:
        Стоимость вызова в USD.
    """
    return (
        pricing.get(model, {}).get("input_price", 0.00) * input_tokens
        + pricing.get(model, {}).get("output_price", 0.00) * output_tokens
    ) / 10**6


def llm_call(
    input,
    structure=None,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.0,
    tools=None,
    pricing: dict = PRICING,
) -> LlmResponse:
    """Сделать синхронный вызов чат-модели.

    Args:
        input: строка запроса (оборачивается в системный + пользовательский
            диалог) либо готовый список сообщений-словарей в формате OpenAI
            (``{"role": "user", "content": "..."}``).
        structure: Pydantic-модель для structured output (``parse``-режим).
        model: имя модели.
        temperature: температура сэмплирования.
        tools: OpenAI-инструменты; если заданы, возвращается message с tool_calls.
        pricing: тарифы для расчёта стоимости.

    Returns:
        LlmResponse с ответом, длительностью, токенами и ценой.
    """
    openai_client = OpenAI(
        timeout=Timeout(
            LLM_TIMEOUT_SEC,
            connect=LLM_CONNECT_TIMEOUT_SEC,
        )
    )

    if isinstance(input, str):
        dialog = [
            {"role": "system", "content": "Ты полезный помощник"},
            {"role": "user", "content": input},
        ]
    else:
        dialog = input

    t0 = time.perf_counter()
    if structure:
        kwargs = dict(
            model=model,
            messages=dialog,
            temperature=temperature,
            response_format=structure,
        )
        # Некоторые OpenAI-совместимые провайдеры (например, GigaChat)
        # отклоняют пустой tools: поле нужно не передавать, если инструментов нет.
        if tools:
            kwargs["tools"] = tools
        raw_response = openai_client.chat.completions.parse(**kwargs)
        response = (
            raw_response.choices[0].message.parsed.model_dump()
            if not tools
            else raw_response.choices[0].message
        )

    else:
        kwargs = dict(model=model, messages=dialog, temperature=temperature)
        if tools:
            kwargs["tools"] = tools
        raw_response = openai_client.chat.completions.create(**kwargs)

        response = (
            raw_response.choices[0].message.content
            if not tools
            else raw_response.choices[0].message
        )

    elapsed_ms = int((time.perf_counter() - t0) * 1_000)
    input_tokens = raw_response.usage.prompt_tokens
    output_tokens = raw_response.usage.completion_tokens
    price = compute_price(pricing, model, input_tokens, output_tokens)

    llm_reponse = LlmResponse(
        response=response,
        elapsed_ms=elapsed_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        price=price,
    )

    return llm_reponse
