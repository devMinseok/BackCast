"""Deterministic in-memory MarketDataProvider for offline tests and synthetic demos."""

from __future__ import annotations

from datetime import date

from backcast.market.base import (
    classify_regime,
    find_price_on_or_after,
    find_price_on_or_before,
)
from backcast.models import MarketRegimeSnapshot, PricePoint, TickerFundamentals


class InMemoryMarketProvider:
    """Offline MarketDataProvider backed by pre-seeded price series and fundamentals."""

    name: str = "in_memory"
    supported_markets: frozenset[str] = frozenset({"US"})

    def __init__(
        self,
        prices: dict[str, list[PricePoint]] | None = None,
        fundamentals: dict[str, TickerFundamentals] | None = None,
        regimes: dict[date, MarketRegimeSnapshot] | None = None,
        benchmark_symbol: str = "SPY",
        supported_markets: frozenset[str] | None = None,
    ) -> None:
        self._prices: dict[str, list[PricePoint]] = {
            k.upper(): sorted(v, key=lambda p: p.date) for k, v in (prices or {}).items()
        }
        self._fundamentals: dict[str, TickerFundamentals] = {
            k.upper(): v for k, v in (fundamentals or {}).items()
        }
        self._regimes: dict[date, MarketRegimeSnapshot] = regimes or {}
        self._benchmark = benchmark_symbol.upper()
        if supported_markets is not None:
            self.supported_markets = supported_markets

    def normalize_ticker(self, raw_ticker: str, market: str | None = None) -> str | None:
        if market is not None and market.upper() not in self.supported_markets:
            return None
        cleaned = raw_ticker.strip().upper().lstrip("$")
        return cleaned if cleaned else None

    def get_benchmark_symbol(self, market: str = "US") -> str:
        return self._benchmark

    def get_price_history(self, ticker: str, start: date, end: date) -> list[PricePoint]:
        series = self._prices.get(ticker.strip().upper(), [])
        return [p for p in series if start <= p.date <= end]

    def get_price_on_date(
        self,
        ticker: str,
        target_date: date,
        *,
        max_forward_days: int = 7,
    ) -> PricePoint | None:
        series = self._prices.get(ticker.strip().upper(), [])
        return find_price_on_or_after(series, target_date, max_forward_days=max_forward_days)

    def get_fundamentals(self, ticker: str) -> TickerFundamentals | None:
        return self._fundamentals.get(ticker.strip().upper())

    def get_market_regime(self, target_date: date) -> MarketRegimeSnapshot | None:
        if target_date in self._regimes:
            return self._regimes[target_date]
        spy = self._prices.get(self._benchmark, [])
        now_pt = find_price_on_or_before(spy, target_date, max_lookback_days=14)
        if now_pt is None:
            return MarketRegimeSnapshot(as_of=target_date, market="US", regime_label="unknown")
        # Compute simple 90d return if available.
        from datetime import timedelta

        prev_pt = find_price_on_or_before(
            spy, target_date - timedelta(days=90), max_lookback_days=14
        )
        ret_90: float | None = None
        if prev_pt and prev_pt.effective_price > 0:
            ret_90 = round(((now_pt.effective_price / prev_pt.effective_price) - 1.0) * 100.0, 2)
        return MarketRegimeSnapshot(
            as_of=target_date,
            market="US",
            benchmark_symbol=self._benchmark,
            benchmark_price=now_pt.effective_price,
            benchmark_90d_return_pct=ret_90,
            vix=16.5,
            us_10y_yield_pct=4.1,
            regime_label=classify_regime(ret_90, 16.5),
        )
