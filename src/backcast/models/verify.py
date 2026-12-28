"""Backtesting verification and creator calibration scorecard models."""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Literal

from pydantic import BaseModel, Field

OutcomeLabel = Literal[
    "hit",
    "miss",
    "neutral",
    "pending",
    "conditional_pending",
    "unverifiable",
]
HitMode = Literal["alpha", "direction"]


class HorizonPerformance(BaseModel):
    """Forward return & alpha performance for one holding horizon."""

    horizon_days: int
    exit_date: date | None = None
    exit_price: float | None = None
    asset_return_pct: float | None = None
    benchmark_return_pct: float | None = None
    alpha_pct: float | None = None
    max_drawdown_pct: float | None = None
    direction_hit: bool | None = None
    beat_benchmark: bool | None = None
    outcome: OutcomeLabel = "pending"


class ClaimVerification(BaseModel):
    """Backtest result for a single DatedClaim."""

    claim_id: str
    video_id: str
    published_at: date
    ticker: str | None
    market: str
    stance: str
    effective_stance: str | None = None
    claim_horizon: str = "medium_term"
    trigger_condition: str | None = None
    expected_direction: str | None = None
    triggered_at: date | None = None
    regime_at_claim: str = "unknown"
    entry_date: date | None = None
    entry_price: float | None = None
    benchmark_symbol: str = "SPY"
    horizons: dict[int, HorizonPerformance] = Field(default_factory=dict)
    primary_horizon_days: int = 90
    primary_outcome: OutcomeLabel = "unverifiable"
    notes: str = ""


class GroupStats(BaseModel):
    """Aggregated hit rate and alpha for a slice (stance, regime, or horizon)."""

    count: int = 0
    evaluated_count: int = 0
    hit_rate_pct: float | None = None
    avg_return_pct: float | None = None
    avg_alpha_pct: float | None = None


class ChannelScorecard(BaseModel):
    """Creator track record and empirical calibration profile."""

    channel_slug: str
    display_name: str
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    primary_horizon_days: int = 90
    hit_mode: HitMode = "alpha"
    entry_lag_days: int = 1
    min_sample_size: int = 5
    sample_sufficient: bool = False
    total_claims: int = 0
    directional_claims: int = 0
    conditional_claims: int = 0
    verified_claims: int = 0
    unverifiable_claims: int = 0
    pending_claims: int = 0
    overall_primary: GroupStats = Field(default_factory=GroupStats)
    by_horizon: dict[int, GroupStats] = Field(default_factory=dict)
    by_stance: dict[str, GroupStats] = Field(default_factory=dict)
    by_regime: dict[str, GroupStats] = Field(default_factory=dict)
    strengths: list[str] = Field(default_factory=list)
    blind_spots: list[str] = Field(default_factory=list)
    calibration_guidance: str = ""
    verifications: list[ClaimVerification] = Field(default_factory=list)
