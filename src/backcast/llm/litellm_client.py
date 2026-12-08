"""LiteLLM-backed structured output client with schema validation & retries."""

from __future__ import annotations

import json
import re
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from backcast.llm.base import LLMUsage

TModel = TypeVar("TModel", bound=BaseModel)

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def _extract_json_payload(raw: str) -> str:
    """Strip markdown code fences or surrounding prose to isolate JSON."""
    text = raw.strip()
    match = _JSON_BLOCK_RE.search(text)
    if match:
        return match.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


class LiteLLMClient:
    """Model-agnostic structured output client powered by LiteLLM."""

    def __init__(
        self,
        model: str = "gemini/gemini-2.5-flash",
        temperature: float = 0.1,
        max_retries: int = 2,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._cost_usd = 0.0
        self._calls = 0

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
    ) -> TModel:
        import litellm

        schema_json = json.dumps(response_model.model_json_schema(), indent=2)
        enriched_system = (
            f"{system_prompt}\n\n"
            "CRITICAL OUTPUT REQUIREMENT:\n"
            "Return ONLY a valid JSON object matching this exact JSON Schema (no markdown prose):\n"
            f"{schema_json}"
        )

        messages: list[dict[str, str]] = [
            {"role": "system", "content": enriched_system},
            {"role": "user", "content": user_prompt},
        ]

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            response: Any = litellm.completion(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                response_format={"type": "json_object"},
            )
            self._record_usage(response)
            content = str(response.choices[0].message.content or "")
            cleaned = _extract_json_payload(content)

            try:
                return response_model.model_validate_json(cleaned)
            except ValidationError as exc:
                last_error = exc
                if attempt < self.max_retries:
                    messages.append({"role": "assistant", "content": content})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Your JSON failed schema validation. Fix all errors and return ONLY valid JSON.\n"
                                f"Validation errors:\n{exc}"
                            ),
                        }
                    )

        raise RuntimeError(
            f"Structured output validation failed after {self.max_retries + 1} attempts: {last_error}"
        )

    def _record_usage(self, response: Any) -> None:
        self._calls += 1
        usage = getattr(response, "usage", None)
        if usage is not None:
            self._prompt_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
            self._completion_tokens += int(getattr(usage, "completion_tokens", 0) or 0)
        try:
            import litellm

            cost = litellm.completion_cost(completion_response=response)
            self._cost_usd += float(cost or 0.0)
        except Exception:
            pass

    def usage_summary(self) -> LLMUsage:
        return LLMUsage(
            prompt_tokens=self._prompt_tokens,
            completion_tokens=self._completion_tokens,
            estimated_cost_usd=round(self._cost_usd, 6),
            calls=self._calls,
        )
