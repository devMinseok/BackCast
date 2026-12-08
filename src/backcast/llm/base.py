"""Model-agnostic LLM client protocol and dry-run token/cost estimator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, TypeVar

from pydantic import BaseModel

TModel = TypeVar("TModel", bound=BaseModel)


@dataclass(frozen=True)
class LLMUsage:
    """Cumulative token and cost statistics for an LLM client session."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    calls: int = 0


@dataclass(frozen=True)
class CostEstimate:
    """Pre-flight dry-run cost estimate."""

    model: str
    call_count: int
    estimated_input_tokens: int
    estimated_output_tokens: int
    estimated_cost_usd: float


class LLMClient(Protocol):
    """Protocol implemented by LiteLLMClient and deterministic MockLLMClient."""

    model: str

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
    ) -> TModel: ...

    def usage_summary(self) -> LLMUsage: ...


# Approximate USD per 1M tokens (input, output) for dry-run guardrails.
_APPROX_RATES_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "claude-3-5-haiku": (0.80, 4.00),
    "claude-3-5-sonnet": (3.00, 15.00),
    "claude-3-7-sonnet": (3.00, 15.00),
    "ollama": (0.0, 0.0),
}


def estimate_tokens(text: str) -> int:
    """Fast heuristic token estimator (~3.6 chars per token across EN/KO mixed finance text)."""
    return max(1, int(len(text) / 3.6))


def estimate_pipeline_cost(
    model: str,
    input_texts: list[str],
    expected_output_tokens_per_call: int = 1200,
) -> CostEstimate:
    """Estimate total tokens and approximate USD cost before calling an LLM API."""
    in_tokens = sum(estimate_tokens(t) for t in input_texts)
    out_tokens = len(input_texts) * expected_output_tokens_per_call

    lower = model.lower()
    in_rate, out_rate = (1.0, 4.0)  # conservative fallback
    for key, rates in _APPROX_RATES_PER_1M.items():
        if key in lower:
            in_rate, out_rate = rates
            break

    cost = (in_tokens / 1_000_000) * in_rate + (out_tokens / 1_000_000) * out_rate
    return CostEstimate(
        model=model,
        call_count=len(input_texts),
        estimated_input_tokens=in_tokens,
        estimated_output_tokens=out_tokens,
        estimated_cost_usd=round(cost, 4),
    )
