"""Deterministic mock LLM client for offline tests and synthetic demos."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

from pydantic import BaseModel

from backcast.llm.base import LLMUsage, estimate_tokens

TModel = TypeVar("TModel", bound=BaseModel)


class MockLLMClient:
    """In-memory programmable LLMClient for fast, zero-cost unit tests & demos."""

    def __init__(
        self,
        handlers: dict[type[BaseModel], Callable[[str, str], BaseModel]] | None = None,
        model: str = "mock/deterministic-v1",
    ) -> None:
        self.model = model
        self._handlers: dict[type[BaseModel], Callable[[str, str], BaseModel]] = handlers or {}
        self.calls: list[dict[str, Any]] = []
        self._prompt_tokens = 0
        self._completion_tokens = 0

    def register(
        self,
        response_model: type[TModel],
        handler: Callable[[str, str], TModel],
    ) -> None:
        self._handlers[response_model] = handler

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
    ) -> TModel:
        self.calls.append(
            {
                "response_model": response_model.__name__,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
            }
        )
        self._prompt_tokens += estimate_tokens(system_prompt + user_prompt)
        handler = self._handlers.get(response_model)
        if handler is None:
            raise KeyError(f"MockLLMClient has no handler registered for {response_model.__name__}")
        result = handler(system_prompt, user_prompt)
        validated = response_model.model_validate(result.model_dump())
        self._completion_tokens += estimate_tokens(validated.model_dump_json())
        return validated

    def usage_summary(self) -> LLMUsage:
        return LLMUsage(
            prompt_tokens=self._prompt_tokens,
            completion_tokens=self._completion_tokens,
            estimated_cost_usd=0.0,
            calls=len(self.calls),
        )
