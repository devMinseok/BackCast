"""Deterministic math tests for BacktestVerifier (returns, directional alpha, drawdown, pending)."""

from __future__ import annotations

from datetime import date, timedelta

from backcast.market.providers.memory import InMemoryMarketProvider
from backcast.market.registry import MarketProviderRegistry
from backcast.models import Citation, DatedClaim, PricePoint
from backcast.verify import BacktestVerifier


def _make_daily(start: date, values: list[float]) -> list[PricePoint]:
    return [
        PricePoint(date=start + timedelta(days=i), close=v, adjusted_close=v)
        for i, v in enumerate(values)
    ]


def test_backtest_bullish_and_bearish_math() -> None:
    start = date(2025, 1, 1)
    # 100 days of daily prices:
    # WIN: 100 -> dips to 80 on day 30 -> ends at 150 on day 90 (+50% return, -20% MDD)
    win_vals = [100.0] * 100
    for i in range(1, 31):
        win_vals[i] = 100.0 - (20.0 * i / 30.0)
    for i in range(31, 100):
        win_vals[i] = 80.0 + (70.0 * (i - 30) / 60.0)

    # LOSE (for bearish hit): 100 -> 70 on day 90 (-30% asset return)
    lose_vals = [100.0 - (30.0 * i / 90.0) for i in range(100)]
    # SPY benchmark: 100 -> 110 on day 90 (+10% bench return)
    spy_vals = [100.0 + (10.0 * i / 90.0) for i in range(100)]

    provider = InMemoryMarketProvider(
        prices={
            "WIN": _make_daily(start, win_vals),
            "LOSE": _make_daily(start, lose_vals),
            "SPY": _make_daily(start, spy_vals),
        }
    )
    registry = MarketProviderRegistry()
    registry.register(provider)

    cite = Citation(video_id="v1", timestamp_sec=10, quote="Test quote")
    claims = [
        DatedClaim(
            id="c_bull_hit",
            channel_slug="ch",
            video_id="v1",
            published_at=start,
            raw_mention="WIN",
            ticker="WIN",
            stance="bullish",
            thesis="Bullish WIN",
            regime_at_claim="risk_on",
            citation=cite,
        ),
        DatedClaim(
            id="c_bear_hit",
            channel_slug="ch",
            video_id="v1",
            published_at=start,
            raw_mention="LOSE",
            ticker="LOSE",
            stance="bearish",
            thesis="Bearish LOSE",
            regime_at_claim="risk_off",
            citation=cite,
        ),
        DatedClaim(
            id="c_pending",
            channel_slug="ch",
            video_id="v1",
            published_at=date(2025, 3, 20),
            raw_mention="WIN",
            ticker="WIN",
            stance="bullish",
            thesis="Recent pending call",
            regime_at_claim="risk_on",
            citation=cite,
        ),
    ]

    verifier = BacktestVerifier(
        market_registry=registry,
        horizons_days=[30, 90],
        primary_horizon_days=90,
        entry_lag_days=0,
        as_of=date(2025, 4, 5),
    )
    sc = verifier.verify_channel("ch", "Test Creator", claims)

    assert sc.directional_claims == 3
    assert sc.verified_claims == 2
    assert sc.pending_claims == 1

    by_id = {v.claim_id: v for v in sc.verifications}
    bull_90 = by_id["c_bull_hit"].horizons[90]
    assert bull_90.outcome == "hit"
    assert bull_90.asset_return_pct == 50.0
    assert bull_90.benchmark_return_pct == 10.0
    assert bull_90.alpha_pct == 40.0
    assert bull_90.max_drawdown_pct == -20.0

    bear_90 = by_id["c_bear_hit"].horizons[90]
    assert bear_90.outcome == "hit"
    assert bear_90.asset_return_pct == -30.0
    # Bearish directional alpha = bench (+10%) - asset (-30%) = +40%
    assert bear_90.alpha_pct == 40.0

    assert by_id["c_pending"].primary_outcome == "pending"
    assert sc.by_horizon[90].hit_rate_pct == 100.0
    assert sc.by_horizon[90].avg_alpha_pct == 40.0
