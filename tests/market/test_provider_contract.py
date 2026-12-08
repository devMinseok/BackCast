"""Shared MarketDataProvider contract tests & registry tests.

Contributors adding a new MarketDataProvider (e.g. KRX, Crypto, JP) should add
their offline/mocked provider fixture to `contract_provider` below.
"""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from backcast.market.base import MarketDataProvider, classify_regime
from backcast.market.providers.memory import InMemoryMarketProvider
from backcast.market.providers.yahoo import YahooFinanceProvider
from backcast.market.registry import MarketProviderRegistry
from backcast.models import PricePoint, TickerFundamentals
from backcast.storage.checkpoint import CheckpointStore


@pytest.fixture
def contract_provider() -> MarketDataProvider:
    start = date(2025, 1, 2)
    series = [
        PricePoint(date=start + timedelta(days=i), close=100.0 + i, adjusted_close=100.0 + i)
        for i in range(120)
        if (start + timedelta(days=i)).weekday() < 5
    ]
    return InMemoryMarketProvider(
        prices={"AAPL": series, "SPY": series},
        fundamentals={
            "AAPL": TickerFundamentals(
                ticker="AAPL",
                market="US",
                as_of=date(2025, 4, 1),
                price=185.0,
                pe_forward=27.5,
            )
        },
    )


def test_provider_satisfies_protocol(contract_provider: MarketDataProvider) -> None:
    assert isinstance(contract_provider, MarketDataProvider)
    assert contract_provider.name
    assert len(contract_provider.supported_markets) >= 1


def test_provider_normalize_and_benchmark(contract_provider: MarketDataProvider) -> None:
    assert contract_provider.normalize_ticker("$aapl", market="US") == "AAPL"
    assert contract_provider.normalize_ticker("AAPL", market="UNSUPPORTED") is None
    assert contract_provider.get_benchmark_symbol("US") == "SPY"


def test_provider_price_lookup_handles_weekends(contract_provider: MarketDataProvider) -> None:
    # 2025-01-04 is Saturday -> should roll forward to Monday 2025-01-06.
    pt = contract_provider.get_price_on_date("AAPL", date(2025, 1, 4))
    assert pt is not None
    assert pt.date == date(2025, 1, 6)


def test_provider_fundamentals_and_regime(contract_provider: MarketDataProvider) -> None:
    fund = contract_provider.get_fundamentals("AAPL")
    assert fund is not None
    assert fund.ticker == "AAPL"
    regime = contract_provider.get_market_regime(date(2025, 4, 10))
    assert regime is not None
    assert regime.regime_label in {"risk_on", "neutral", "elevated_vol", "risk_off", "unknown"}


def test_yahoo_provider_ticker_normalization_and_cache(tmp_path) -> None:
    store = CheckpointStore(tmp_path / "cache.sqlite3")
    provider = YahooFinanceProvider(cache=store)
    assert provider.normalize_ticker("NASDAQ:nvda") == "NVDA"
    assert provider.normalize_ticker("$BRK-B") == "BRK-B"
    assert provider.normalize_ticker("005930", market="KR") is None
    assert provider.normalize_ticker("not a valid ticker!!!") is None

    # Pre-seed SQLite cache and ensure history reads from cache without network.
    pts = [
        PricePoint(date=date(2025, 1, 2), close=100.0, adjusted_close=100.0),
        PricePoint(date=date(2025, 1, 3), close=102.0, adjusted_close=102.0),
        PricePoint(date=date(2025, 1, 6), close=104.0, adjusted_close=104.0),
    ]
    store.save_prices("us_yahoo", "NVDA", pts)
    cached = provider.get_price_history("NVDA", date(2025, 1, 2), date(2025, 1, 6))
    assert len(cached) == 3
    assert cached[-1].effective_price == 104.0


def test_registry_routing_and_extensibility() -> None:
    registry = MarketProviderRegistry()
    us = InMemoryMarketProvider(supported_markets=frozenset({"US"}), benchmark_symbol="SPY")
    kr = InMemoryMarketProvider(supported_markets=frozenset({"KR"}), benchmark_symbol="KOSPI")
    kr.name = "kr_mock"

    registry.register(us)
    registry.register(kr)

    assert registry.supported_markets() == ["KR", "US"]
    assert registry.get_for_market("US").get_benchmark_symbol("US") == "SPY"
    assert registry.get_for_market("KR").get_benchmark_symbol("KR") == "KOSPI"
    with pytest.raises(KeyError, match=r"CONTRIBUTING\.md"):
        registry.get_for_market("JP")


def test_classify_regime_thresholds() -> None:
    assert classify_regime(10.0, 14.0) == "risk_on"
    assert classify_regime(2.0, 23.0) == "elevated_vol"
    assert classify_regime(-10.0, 18.0) == "risk_off"
    assert classify_regime(5.0, 32.0) == "risk_off"
    assert classify_regime(1.0, 15.0) == "neutral"
    assert classify_regime(None, None) == "unknown"
