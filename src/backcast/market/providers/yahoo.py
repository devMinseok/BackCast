"""Built-in US market data provider backed by Yahoo Finance (yfinance) with SQLite caching."""

from __future__ import annotations

import itertools
import logging
import re
from datetime import date, timedelta
from typing import Any

from backcast.market.base import (
    classify_regime,
    find_price_on_or_after,
    find_price_on_or_before,
)
from backcast.models import MarketRegimeSnapshot, PricePoint, TickerFundamentals
from backcast.storage.checkpoint import CheckpointStore

logger = logging.getLogger(__name__)

_US_TICKER_RE = re.compile(r"^[A-Z^][A-Z0-9.\-=]{0,11}$")
_KR_CODE_RE = re.compile(r"^\d{6}(\.(KS|KQ))?$")

_GLOBAL_ALIASES: dict[str, str] = {
    "GOLD": "GC=F",
    "금": "GC=F",
    "SILVER": "SI=F",
    "은": "SI=F",
    "OIL": "CL=F",
    "WTI": "CL=F",
    "원유": "CL=F",
    "DXY": "DX-Y.NYB",
    "달러인덱스": "DX-Y.NYB",
    "USDKRW": "KRW=X",
    "USD/KRW": "KRW=X",
    "원달러": "KRW=X",
    "원/달러": "KRW=X",
    "환율": "KRW=X",
    "BTC": "BTC-USD",
    "BITCOIN": "BTC-USD",
    "비트코인": "BTC-USD",
    "ETH": "ETH-USD",
    "SP500": "SPY",
    "S&P500": "SPY",
    "S&P 500": "SPY",
    "NASDAQ": "QQQ",
    "나스닥": "QQQ",
}


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if num != num:  # NaN check
        return None
    return num


class YahooFinanceProvider:
    """Default US equity/ETF/index MarketDataProvider using yfinance + optional SQLite cache."""

    name: str = "us_yahoo"
    supported_markets: frozenset[str] = frozenset({"US", "FX", "COMMODITY", "MACRO"})

    def __init__(self, cache: CheckpointStore | None = None) -> None:
        self._cache = cache

    def normalize_ticker(self, raw_ticker: str, market: str | None = None) -> str | None:
        if market is not None and market.upper() not in self.supported_markets:
            return None
        raw = raw_ticker.strip()
        upper = raw.upper().lstrip("$")
        if raw in _GLOBAL_ALIASES:
            return _GLOBAL_ALIASES[raw]
        if upper in _GLOBAL_ALIASES:
            return _GLOBAL_ALIASES[upper]
        if ":" in upper:
            prefix, symbol = upper.split(":", 1)
            if prefix in {"NASDAQ", "NYSE", "AMEX", "ARCA", "US", "FX", "COMEX", "NYMEX"}:
                upper = symbol.strip()
        if _KR_CODE_RE.match(upper):
            return None
        if not upper or not _US_TICKER_RE.match(upper):
            return None
        return upper

    def get_benchmark_symbol(self, market: str = "US") -> str:
        code = market.upper()
        if code == "FX":
            return "DX-Y.NYB"
        return "SPY"

    def get_price_history(self, ticker: str, start: date, end: date) -> list[PricePoint]:
        symbol = ticker.strip().upper()
        if end < start:
            return []

        if self._cache is not None:
            cached = self._cache.get_prices(self.name, symbol, start, end)
            if cached and _covers_range(cached, start, end):
                return cached

        points = self._fetch_history_remote(symbol, start, end)
        if self._cache is not None and points:
            self._cache.save_prices(self.name, symbol, points)
        return points

    def get_price_on_date(
        self,
        ticker: str,
        target_date: date,
        *,
        max_forward_days: int = 7,
    ) -> PricePoint | None:
        end = target_date + timedelta(days=max_forward_days + 2)
        points = self.get_price_history(ticker, target_date, end)
        return find_price_on_or_after(points, target_date, max_forward_days=max_forward_days)

    def get_fundamentals(self, ticker: str) -> TickerFundamentals | None:
        import yfinance as yf

        symbol = self.normalize_ticker(ticker) or ticker.strip().upper()
        try:
            tk = yf.Ticker(symbol)
            info: dict[str, Any] = dict(tk.info or {})
        except Exception as exc:
            logger.warning("Failed to fetch yfinance fundamentals for %s: %s", symbol, exc)
            return None

        today = date.today()
        hist = self.get_price_history(symbol, today - timedelta(days=380), today)
        price = _safe_float(info.get("currentPrice") or info.get("regularMarketPrice"))
        if price is None and hist:
            price = hist[-1].effective_price

        ret_90 = _trailing_return(hist, today, 90)
        ret_365 = _trailing_return(hist, today, 365)

        rev_growth = _safe_float(info.get("revenueGrowth"))
        profit_margin = _safe_float(info.get("profitMargins"))
        roe = _safe_float(info.get("returnOnEquity"))

        return TickerFundamentals(
            ticker=symbol,
            market="US",
            as_of=today,
            name=info.get("shortName") or info.get("longName"),
            sector=info.get("sector"),
            industry=info.get("industry"),
            currency=str(info.get("currency") or "USD"),
            price=price,
            market_cap=_safe_float(info.get("marketCap")),
            pe_trailing=_safe_float(info.get("trailingPE")),
            pe_forward=_safe_float(info.get("forwardPE")),
            price_to_sales=_safe_float(info.get("priceToSalesTrailing12Months")),
            price_to_book=_safe_float(info.get("priceToBook")),
            ev_to_ebitda=_safe_float(info.get("enterpriseToEbitda")),
            revenue_growth_pct=round(rev_growth * 100, 2) if rev_growth is not None else None,
            profit_margin_pct=round(profit_margin * 100, 2) if profit_margin is not None else None,
            free_cash_flow=_safe_float(info.get("freeCashflow")),
            debt_to_equity=_safe_float(info.get("debtToEquity")),
            return_on_equity_pct=round(roe * 100, 2) if roe is not None else None,
            fifty_two_week_high=_safe_float(info.get("fiftyTwoWeekHigh")),
            fifty_two_week_low=_safe_float(info.get("fiftyTwoWeekLow")),
            return_90d_pct=ret_90,
            return_365d_pct=ret_365,
        )

    def get_market_regime(self, target_date: date) -> MarketRegimeSnapshot | None:
        start = target_date - timedelta(days=105)
        end = target_date + timedelta(days=2)

        spy_hist = self.get_price_history("SPY", start, end)
        vix_hist = self.get_price_history("^VIX", target_date - timedelta(days=10), end)
        tnx_hist = self.get_price_history("^TNX", target_date - timedelta(days=10), end)

        spy_now = find_price_on_or_before(spy_hist, target_date)
        spy_prev = find_price_on_or_before(spy_hist, target_date - timedelta(days=90), 10)

        ret_90: float | None = None
        if spy_now and spy_prev and spy_prev.effective_price > 0:
            ret_90 = round(((spy_now.effective_price / spy_prev.effective_price) - 1.0) * 100.0, 2)

        vix_pt = find_price_on_or_before(vix_hist, target_date)
        tnx_pt = find_price_on_or_before(tnx_hist, target_date)
        vix_val = round(vix_pt.close, 2) if vix_pt else None
        # ^TNX on Yahoo is reported as yield % (e.g. 4.25) or tenths in older feeds; normalize safely.
        tnx_val: float | None = None
        if tnx_pt is not None:
            tnx_val = round(tnx_pt.close / 10.0 if tnx_pt.close > 20.0 else tnx_pt.close, 2)

        return MarketRegimeSnapshot(
            as_of=target_date,
            market="US",
            benchmark_symbol="SPY",
            benchmark_price=round(spy_now.effective_price, 2) if spy_now else None,
            benchmark_90d_return_pct=ret_90,
            vix=vix_val,
            us_10y_yield_pct=tnx_val,
            regime_label=classify_regime(ret_90, vix_val),
        )

    def _fetch_history_remote(self, symbol: str, start: date, end: date) -> list[PricePoint]:
        import yfinance as yf

        try:
            # yfinance end date is exclusive, add buffer day.
            df = yf.Ticker(symbol).history(
                start=start.isoformat(),
                end=(end + timedelta(days=2)).isoformat(),
                auto_adjust=False,
            )
        except Exception as exc:
            logger.warning("yfinance history error for %s: %s", symbol, exc)
            return []

        if df is None or df.empty:
            return []

        points: list[PricePoint] = []
        for idx, row in df.iterrows():
            dt = idx.date() if hasattr(idx, "date") else date.fromisoformat(str(idx)[:10])
            if dt < start or dt > end:
                continue
            close = _safe_float(row.get("Close"))
            if close is None or close <= 0:
                continue
            adj = _safe_float(row.get("Adj Close"))
            vol_raw = _safe_float(row.get("Volume"))
            points.append(
                PricePoint(
                    date=dt,
                    close=round(close, 4),
                    adjusted_close=round(adj, 4) if adj is not None else None,
                    volume=int(vol_raw) if vol_raw is not None else None,
                )
            )
        return points


def _covers_range(
    points: list[PricePoint],
    start: date,
    end: date,
    *,
    max_gap_days: int = 12,
) -> bool:
    """Verify cached daily points cover both endpoints AND contain no interior gaps."""
    if not points:
        return False
    first_dt = points[0].date
    last_dt = points[-1].date
    if (first_dt - start).days > 5 or (end - last_dt).days > 5:
        return False
    for prev, curr in itertools.pairwise(points):
        if (curr.date - prev.date).days > max_gap_days:
            return False
    return True


def _trailing_return(points: list[PricePoint], as_of: date, days: int) -> float | None:
    if not points:
        return None
    latest = find_price_on_or_before(points, as_of, max_lookback_days=10)
    past = find_price_on_or_before(points, as_of - timedelta(days=days), max_lookback_days=10)
    if latest and past and past.effective_price > 0:
        return round(((latest.effective_price / past.effective_price) - 1.0) * 100.0, 2)
    return None
