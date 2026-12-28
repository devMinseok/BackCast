"""Market data domain models shared across providers, ingestion, verification, and advice."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

RegimeLabel = Literal["risk_on", "neutral", "elevated_vol", "risk_off", "unknown"]


class PricePoint(BaseModel):
    """Single trading-day price observation."""

    date: date
    close: float
    adjusted_close: float | None = None
    volume: int | None = None

    @property
    def effective_price(self) -> float:
        return self.adjusted_close if self.adjusted_close is not None else self.close


class MarketRegimeSnapshot(BaseModel):
    """Macro/market regime snapshot attached at video publish date or analysis date."""

    as_of: date
    market: str = "US"
    benchmark_symbol: str = "SPY"
    benchmark_price: float | None = None
    benchmark_90d_return_pct: float | None = None
    vix: float | None = None
    us_10y_yield_pct: float | None = None
    usdkrw: float | None = None
    regime_label: RegimeLabel = "unknown"

    def summary_line(self) -> str:
        parts = [
            f"Date={self.as_of.isoformat()}",
            f"Market={self.market}",
            f"Regime={self.regime_label}",
        ]
        if self.benchmark_price is not None:
            parts.append(f"{self.benchmark_symbol}={self.benchmark_price:.2f}")
        if self.benchmark_90d_return_pct is not None:
            parts.append(f"90dRet={self.benchmark_90d_return_pct:+.1f}%")
        if self.vix is not None:
            parts.append(f"VIX={self.vix:.1f}")
        if self.us_10y_yield_pct is not None:
            parts.append(f"US10Y={self.us_10y_yield_pct:.2f}%")
        if self.usdkrw is not None:
            parts.append(f"USD/KRW={self.usdkrw:,.1f}")
        return " | ".join(parts)


class TickerFundamentals(BaseModel):
    """Point-in-time snapshot of live market & fundamental metrics for advisory scoring."""

    ticker: str
    market: str = "US"
    as_of: date
    name: str | None = None
    sector: str | None = None
    industry: str | None = None
    currency: str = "USD"
    price: float | None = None
    market_cap: float | None = None
    pe_trailing: float | None = None
    pe_forward: float | None = None
    price_to_sales: float | None = None
    price_to_book: float | None = None
    ev_to_ebitda: float | None = None
    revenue_growth_pct: float | None = None
    profit_margin_pct: float | None = None
    free_cash_flow: float | None = None
    debt_to_equity: float | None = None
    return_on_equity_pct: float | None = None
    fifty_two_week_high: float | None = None
    fifty_two_week_low: float | None = None
    return_90d_pct: float | None = None
    return_365d_pct: float | None = None
    extra_metrics: dict[str, float | str | None] = Field(default_factory=dict)
