"""Four-layer distilled investment persona & dated claim schemas."""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Literal

from pydantic import BaseModel, Field

from backcast.models.video import Citation

Stance = Literal["bullish", "bearish", "neutral", "avoid", "conditional"]
DirectionalStance = Literal["bullish", "bearish", "avoid"]
ConditionStatus = Literal["untriggered", "triggered", "invalidated", "unknown"]
TimeHorizon = Literal["short_term", "medium_term", "long_term", "unspecified"]
ChecklistCategory = Literal[
    "macro",
    "industry",
    "moat",
    "financials",
    "valuation",
    "catalysts",
    "risk",
    "technicals",
]


class Heuristic(BaseModel):
    """Timeless If-Then investing principle distilled from a creator's videos."""

    id: str
    rule: str = Field(description="Concise statement of the investing rule.")
    condition: str = Field(description="When this rule applies.")
    action: str = Field(description="Recommended decision or filter.")
    rationale: str = Field(description="Why the creator follows this rule.")
    category: ChecklistCategory = "financials"
    citations: list[Citation] = Field(min_length=1)


class ChecklistItem(BaseModel):
    """Structured rubric item used to score any ticker from the creator's perspective."""

    id: str
    category: ChecklistCategory
    criterion: str = Field(description="What to evaluate.")
    weight: float = Field(default=1.0, ge=0.1, le=5.0)
    bullish_signal: str = Field(description="What counts as a strong positive pass.")
    red_flag: str = Field(description="What counts as a dealbreaker or warning.")
    citations: list[Citation] = Field(min_length=1)


class DatedClaim(BaseModel):
    """Point-in-time directional view or call on a ticker/sector with invalidation criteria."""

    id: str
    channel_slug: str
    video_id: str
    video_title: str = ""
    published_at: date
    raw_mention: str = Field(description="Asset name as spoken in the video.")
    ticker: str | None = Field(default=None, description="Normalized ticker symbol if applicable.")
    market: str = Field(default="US", description="Market code, e.g., US, KR, CRYPTO.")
    stance: Stance
    conviction: Literal["low", "medium", "high"] = "medium"
    horizon: TimeHorizon = "medium_term"
    thesis: str
    trigger_condition: str | None = Field(
        default=None,
        description="For stance='conditional': observable macro/price trigger (e.g. 'Fed cuts rates').",
    )
    expected_direction: DirectionalStance | None = Field(
        default=None,
        description="For stance='conditional': expected directional stance once triggered.",
    )
    condition_status: ConditionStatus = Field(
        default="unknown",
        description="Lifecycle state of a conditional claim's trigger.",
    )
    triggered_at: date | None = Field(
        default=None,
        description="Date when the conditional trigger was observed as met (starts backtest window).",
    )
    catalysts: list[str] = Field(default_factory=list)
    invalidation_conditions: list[str] = Field(default_factory=list)
    regime_at_claim: str = "unknown"
    citation: Citation


class PersonaProfile(BaseModel):
    """Consolidated four-layer investment persona distilled across a creator's videos."""

    channel_slug: str
    display_name: str
    investment_style: str = Field(
        description="e.g. Quality GARP, Macro Top-Down, Deep Value, Cyclical Semis"
    )
    core_philosophy: str
    tone_notes: str = Field(default="", description="Communication style & analytical habits.")
    known_biases: list[str] = Field(default_factory=list)
    heuristics: list[Heuristic] = Field(default_factory=list)
    checklist: list[ChecklistItem] = Field(default_factory=list)
    source_video_count: int = 0
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class VideoExtractionResult(BaseModel):
    """Intermediate LLM structured output extracted from a single video."""

    heuristics: list[Heuristic] = Field(default_factory=list)
    checklist_items: list[ChecklistItem] = Field(default_factory=list)
    claims: list[DatedClaim] = Field(default_factory=list)
    style_observations: list[str] = Field(default_factory=list)
    detected_biases: list[str] = Field(default_factory=list)
