"""Market data provider protocol and registry exports."""

from backcast.market.base import (
    MarketDataProvider,
    classify_regime,
    find_price_on_or_after,
    find_price_on_or_before,
)
from backcast.market.registry import ENTRY_POINT_GROUP, MarketProviderRegistry

__all__ = [
    "ENTRY_POINT_GROUP",
    "MarketDataProvider",
    "MarketProviderRegistry",
    "classify_regime",
    "find_price_on_or_after",
    "find_price_on_or_before",
]
