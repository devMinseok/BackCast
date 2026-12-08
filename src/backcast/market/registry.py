"""Registry & entry-point plugin discovery for MarketDataProviders."""

from __future__ import annotations

import logging
from importlib.metadata import entry_points

from backcast.market.base import MarketDataProvider
from backcast.storage.checkpoint import CheckpointStore

logger = logging.getLogger(__name__)

ENTRY_POINT_GROUP = "backcast.market_providers"


class MarketProviderRegistry:
    """Routes market requests to built-in or third-party MarketDataProvider plugins."""

    def __init__(self) -> None:
        self._by_name: dict[str, MarketDataProvider] = {}
        self._by_market: dict[str, MarketDataProvider] = {}

    def register(self, provider: MarketDataProvider, *, override: bool = True) -> None:
        """Register a provider instance for all its declared `supported_markets`."""
        self._by_name[provider.name] = provider
        for market in provider.supported_markets:
            code = market.upper()
            if override or code not in self._by_market:
                self._by_market[code] = provider

    def get_for_market(self, market: str = "US") -> MarketDataProvider:
        """Resolve the provider responsible for `market` (e.g. 'US', 'KR', 'CRYPTO')."""
        code = market.upper()
        if code not in self._by_market:
            available = ", ".join(sorted(self._by_market.keys())) or "none"
            raise KeyError(
                f"No MarketDataProvider registered for market '{code}'. "
                f"Registered markets: {available}. "
                "See CONTRIBUTING.md to add a new market provider."
            )
        return self._by_market[code]

    def get_by_name(self, name: str) -> MarketDataProvider:
        if name not in self._by_name:
            raise KeyError(f"Unknown MarketDataProvider '{name}'.")
        return self._by_name[name]

    def supported_markets(self) -> list[str]:
        return sorted(self._by_market.keys())

    def providers(self) -> list[MarketDataProvider]:
        return list(self._by_name.values())

    @classmethod
    def create_default(
        cls,
        cache: CheckpointStore | None = None,
        discover_plugins: bool = True,
    ) -> MarketProviderRegistry:
        """Build registry with built-in US Yahoo provider + any installed entry-point plugins."""
        from backcast.market.providers.yahoo import YahooFinanceProvider

        registry = cls()
        registry.register(YahooFinanceProvider(cache=cache))

        if discover_plugins:
            for ep in entry_points(group=ENTRY_POINT_GROUP):
                if ep.name in registry._by_name:
                    continue
                try:
                    provider_cls = ep.load()
                    try:
                        instance = provider_cls(cache=cache)
                    except TypeError:
                        instance = provider_cls()
                    if isinstance(instance, MarketDataProvider):
                        registry.register(instance, override=False)
                except Exception as exc:  # pragma: no cover - defensive plugin guard
                    logger.warning("Failed to load market provider plugin '%s': %s", ep.name, exc)

        return registry
