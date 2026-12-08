"""Pluggable MarketDataProvider protocol and market utility helpers.

External contributors can add new markets (e.g. KRX, Crypto, JP, EU) by implementing
`MarketDataProvider` and registering an entry point under `backcast.market_providers`.
"""

from __future__ import annotations

from datetime import date
from typing import Protocol, runtime_checkable

from backcast.models import (
    MarketRegimeSnapshot,
    PricePoint,
    RegimeLabel,
    TickerFundamentals,
)


@runtime_checkable
class MarketDataProvider(Protocol):
    """Contract that every market data plugin must satisfy."""

    name: str
    supported_markets: frozenset[str]

    def normalize_ticker(self, raw_ticker: str, market: str | None = None) -> str | None:
        """Normalize a raw mention/symbol into the provider's canonical ticker, or None if invalid."""
        ...

    def get_benchmark_symbol(self, market: str = "US") -> str:
        """Return the default benchmark symbol (e.g. 'SPY' for US, 'KOSPI' for KR)."""
        ...

    def get_price_history(self, ticker: str, start: date, end: date) -> list[PricePoint]:
        """Return chronological trading-day prices between `start` and `end` inclusive."""
        ...

    def get_price_on_date(
        self,
        ticker: str,
        target_date: date,
        *,
        max_forward_days: int = 7,
    ) -> PricePoint | None:
        """Return the price on `target_date`, or the next trading day within `max_forward_days`."""
        ...

    def get_fundamentals(self, ticker: str) -> TickerFundamentals | None:
        """Return latest live fundamentals snapshot for advisory checklist scoring."""
        ...

    def get_market_regime(self, target_date: date) -> MarketRegimeSnapshot | None:
        """Return macro/volatility regime snapshot around `target_date`."""
        ...


def find_price_on_or_after(
    points: list[PricePoint],
    target_date: date,
    max_forward_days: int = 7,
) -> PricePoint | None:
    """Find first trading-day PricePoint on or after `target_date` within window."""
    for point in sorted(points, key=lambda p: p.date):
        delta = (point.date - target_date).days
        if 0 <= delta <= max_forward_days:
            return point
    return None


def find_price_on_or_before(
    points: list[PricePoint],
    target_date: date,
    max_lookback_days: int = 7,
) -> PricePoint | None:
    """Find closest trading-day PricePoint on or before `target_date` within window."""
    for point in sorted(points, key=lambda p: p.date, reverse=True):
        delta = (target_date - point.date).days
        if 0 <= delta <= max_lookback_days:
            return point
    return None


def classify_regime(
    benchmark_90d_return_pct: float | None,
    vix: float | None,
) -> RegimeLabel:
    """Classify market regime deterministically from 90d benchmark momentum and VIX."""
    if vix is not None and vix >= 28.0:
        return "risk_off"
    if benchmark_90d_return_pct is not None and benchmark_90d_return_pct <= -8.0:
        return "risk_off"
    if vix is not None and vix >= 20.0:
        return "elevated_vol"
    if benchmark_90d_return_pct is not None and benchmark_90d_return_pct >= 5.0:
        return "risk_on"
    if benchmark_90d_return_pct is not None or vix is not None:
        return "neutral"
    return "unknown"
