# Contributing to BackCast

Thank you for considering contributing to **BackCast**! We especially welcome new **Market Data Providers** (e.g., Korea KRX/DART, Crypto, Japan, Europe), evaluation benchmarks, and prompt/schema improvements.

---

## Development Setup

```bash
# 1. Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Sync virtual environment with dev dependencies
uv sync --extra dev

# 3. Run quality checks
uv run ruff check src tests
uv run mypy src
uv run pytest
```

---

## Adding a New Market Data Provider (e.g. KRX, Crypto, JP)

BackCast separates market data fetching behind the `MarketDataProvider` protocol so new markets can be contributed cleanly in one module without touching core backtesting or advisory logic.

### Step 1: Create your provider module
Add a new file under `src/backcast/market/providers/`, for example `src/backcast/market/providers/krx.py`:

```python
from datetime import date
from backcast.market.base import (
    MarketRegimeSnapshot,
    PricePoint,
    TickerFundamentals,
)


class KRXProvider:
    name: str = "kr_krx"
    supported_markets: frozenset[str] = frozenset({"KR"})

    def normalize_ticker(self, raw_ticker: str, market: str | None = None) -> str | None:
        # e.g., "005930" -> "005930.KS" or "KRX:005930"
        ...

    def get_benchmark_symbol(self, market: str = "KR") -> str:
        return "KOSPI"

    def get_price_on_date(self, ticker: str, target_date: date) -> PricePoint | None:
        ...

    def get_price_history(self, ticker: str, start: date, end: date) -> list[PricePoint]:
        ...

    def get_fundamentals(self, ticker: str) -> TickerFundamentals | None:
        ...

    def get_market_regime(self, target_date: date) -> MarketRegimeSnapshot | None:
        ...
```

### Step 2: Register the provider
Register it in `pyproject.toml` under `[project.entry-points."backcast.market_providers"]`:

```toml
[project.entry-points."backcast.market_providers"]
us_yahoo = "backcast.market.providers.yahoo:YahooFinanceProvider"
kr_krx = "backcast.market.providers.krx:KRXProvider"
```

External third-party packages can also expose the same `entry-points` group without modifying BackCast itself.

### Step 3: Pass the Provider Contract Tests
Add your provider (with offline/mocked fixtures so CI stays deterministic and fast) to `tests/market/test_provider_contract.py`.

### Step 4: Keep Real Creator Data Out of PRs
Never commit real YouTube creator transcripts, real persona playbooks, or real creator scorecards to this repository. Use synthetic fixtures only.

---

## Pull Request Checklist

- [ ] `uv run ruff check src tests` passes
- [ ] `uv run ruff format --check src tests` passes
- [ ] `uv run mypy src` passes with zero errors
- [ ] `uv run pytest` passes with tests covering new functionality
- [ ] No real creator data or API keys committed
