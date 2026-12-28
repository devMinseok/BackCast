"""Built-in Korea (KRX / KOSPI / KOSDAQ / USD-KRW) market provider backed by Yahoo Finance."""

from __future__ import annotations

import itertools
import math
import re
from datetime import date, timedelta

from backcast.market.base import classify_regime, find_price_on_or_before
from backcast.market.providers.yahoo import YahooFinanceProvider
from backcast.models import MarketRegimeSnapshot, PricePoint, TickerFundamentals

_KR_SIX_DIGIT_RE = re.compile(r"^(\d{6})$")
_KR_SUFFIX_RE = re.compile(r"^(\d{6})\.(KS|KQ)$")

_KR_ALIASES: dict[str, str] = {
    "KOSPI": "^KS11",
    "코스피": "^KS11",
    "^KS11": "^KS11",
    "KOSDAQ": "^KQ11",
    "코스닥": "^KQ11",
    "^KQ11": "^KQ11",
    "USDKRW": "KRW=X",
    "USD/KRW": "KRW=X",
    "KRW=X": "KRW=X",
    "원달러": "KRW=X",
    "원/달러": "KRW=X",
    "환율": "KRW=X",
}


def _realized_annualized_vol_pct(points: list[PricePoint], window: int = 20) -> float | None:
    """Compute trailing realized annualized volatility (%) as a local VIX proxy when needed."""
    recent = points[-(window + 1) :]
    if len(recent) < 6:
        return None
    log_rets: list[float] = []
    for prev, curr in itertools.pairwise(recent):
        if prev.effective_price > 0 and curr.effective_price > 0:
            log_rets.append(math.log(curr.effective_price / prev.effective_price))
    if len(log_rets) < 5:
        return None
    mean = sum(log_rets) / len(log_rets)
    var = sum((r - mean) ** 2 for r in log_rets) / (len(log_rets) - 1)
    return round(math.sqrt(var) * math.sqrt(252.0) * 100.0, 2)


class KoreaYahooProvider(YahooFinanceProvider):
    """Korea equity/index/FX MarketDataProvider (KRX .KS/.KQ, ^KS11 KOSPI, KRW=X)."""

    name: str = "kr_yahoo"
    supported_markets: frozenset[str] = frozenset({"KR"})

    def normalize_ticker(self, raw_ticker: str, market: str | None = None) -> str | None:
        if market is not None and market.upper() not in self.supported_markets:
            return None
        raw = raw_ticker.strip()
        upper = raw.upper().lstrip("$")
        if raw in _KR_ALIASES:
            return _KR_ALIASES[raw]
        if upper in _KR_ALIASES:
            return _KR_ALIASES[upper]

        default_suffix = "KS"
        if ":" in upper:
            prefix, symbol = upper.split(":", 1)
            if prefix in {"KRX", "KOSPI", "KR"}:
                upper = symbol.strip()
                default_suffix = "KS"
            elif prefix == "KOSDAQ":
                upper = symbol.strip()
                default_suffix = "KQ"

        if _KR_SUFFIX_RE.match(upper):
            return upper
        m = _KR_SIX_DIGIT_RE.match(upper)
        if m:
            return f"{m.group(1)}.{default_suffix}"
        return None

    def get_benchmark_symbol(self, market: str = "KR") -> str:
        return "^KS11"

    def get_fundamentals(self, ticker: str) -> TickerFundamentals | None:
        norm = self.normalize_ticker(ticker, market="KR")
        if not norm:
            return None
        fund = super().get_fundamentals(norm)
        if fund is not None:
            fund.market = "KR"
            if not fund.currency or fund.currency == "USD":
                fund.currency = "KRW"
        return fund

    def get_market_regime(self, target_date: date) -> MarketRegimeSnapshot | None:
        """Compute Korea market regime from KOSPI (^KS11) momentum, realized vol, and USD/KRW."""
        start = target_date - timedelta(days=105)
        end = target_date + timedelta(days=2)

        kospi_hist = self.get_price_history("^KS11", start, end)
        fx_hist = self.get_price_history("KRW=X", target_date - timedelta(days=10), end)
        vix_hist = self.get_price_history("^VIX", target_date - timedelta(days=10), end)

        kospi_now = find_price_on_or_before(kospi_hist, target_date)
        kospi_prev = find_price_on_or_before(kospi_hist, target_date - timedelta(days=90), 10)

        ret_90: float | None = None
        if kospi_now and kospi_prev and kospi_prev.effective_price > 0:
            ret_90 = round(
                ((kospi_now.effective_price / kospi_prev.effective_price) - 1.0) * 100.0, 2
            )

        up_to_date = [p for p in kospi_hist if p.date <= target_date]
        local_vol = _realized_annualized_vol_pct(up_to_date)
        vix_pt = find_price_on_or_before(vix_hist, target_date)
        vix_val = round(vix_pt.close, 2) if vix_pt else None
        effective_vol = (
            max(local_vol, vix_val)
            if (local_vol is not None and vix_val is not None)
            else (local_vol if local_vol is not None else vix_val)
        )

        fx_pt = find_price_on_or_before(fx_hist, target_date)
        usdkrw_val = round(fx_pt.close, 2) if fx_pt else None

        return MarketRegimeSnapshot(
            as_of=target_date,
            market="KR",
            benchmark_symbol="^KS11",
            benchmark_price=round(kospi_now.effective_price, 2) if kospi_now else None,
            benchmark_90d_return_pct=ret_90,
            vix=effective_vol,
            usdkrw=usdkrw_val,
            regime_label=classify_regime(ret_90, effective_vol),
        )
