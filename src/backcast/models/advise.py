"""Live advisory, checklist scoring, and Investment Committee (IC) report models."""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Literal

from pydantic import BaseModel, Field

from backcast.models.market import MarketRegimeSnapshot, TickerFundamentals
from backcast.models.persona import Stance


class ChecklistScore(BaseModel):
    """Score assigned to one checklist criterion for a target ticker."""

    checklist_id: str
    criterion: str
    score: int = Field(ge=1, le=5, description="1 = Red flag, 3 = Mixed, 5 = Strong pass")
    evidence: str = Field(description="Grounded evidence from live fundamentals/data.")


class PersonaAssessment(BaseModel):
    """Single creator persona's calibrated assessment of a target ticker."""

    channel_slug: str
    display_name: str
    stance: Stance
    conviction: Literal["low", "medium", "high"]
    weighted_score: float = Field(ge=0.0, le=5.0)
    summary: str
    checklist_scores: list[ChecklistScore] = Field(default_factory=list)
    applied_heuristics: list[str] = Field(default_factory=list)
    calibration_warning: str = Field(
        default="",
        description="Empirical caveat derived from this persona's backtested blind spots.",
    )
    invalidation_conditions: list[str] = Field(default_factory=list)


class RedTeamCritique(BaseModel):
    """Devil's Advocate critique challenging consensus and hidden assumptions."""

    primary_bear_case: str
    hidden_assumptions: list[str] = Field(default_factory=list)
    disconfirming_metrics_to_watch: list[str] = Field(default_factory=list)
    pre_mortem: str = Field(
        description="If this investment loses 40% in 12 months, what most likely happened?"
    )


class CommitteeReport(BaseModel):
    """Final advisory output combining one or more calibrated personas + optional red-team."""

    ticker: str
    market: str = "US"
    as_of: date
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    fundamentals: TickerFundamentals | None = None
    market_regime: MarketRegimeSnapshot | None = None
    assessments: list[PersonaAssessment] = Field(default_factory=list)
    red_team: RedTeamCritique | None = None
    synthesis: str
    actionable_checklist: list[str] = Field(default_factory=list)
    disclaimer: str = (
        "For research and educational purposes only. BackCast does not provide financial advice."
    )
