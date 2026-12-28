"""Shared fixtures."""

import pytest

from backcast.ingest import youtube as yt_mod


@pytest.fixture(autouse=True)
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Record pacing delays instead of waiting."""
    calls: list[float] = []
    monkeypatch.setattr(yt_mod, "_sleep", calls.append)
    return calls
