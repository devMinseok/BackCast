"""Unit tests for LLM JSON extraction helpers and mocked YouTube ingestion."""

from __future__ import annotations

from datetime import date

import pytest

from backcast.ingest import youtube as yt_mod
from backcast.ingest.youtube import YouTubeIngestor, slugify_channel
from backcast.llm.litellm_client import _extract_json_payload
from backcast.market.providers.memory import InMemoryMarketProvider
from backcast.market.registry import MarketProviderRegistry
from backcast.models import MarketRegimeSnapshot, TranscriptSegment
from backcast.storage import CheckpointStore


def test_extract_json_payload_handles_fences_and_prose() -> None:
    fenced = 'Here is the output:\n```json\n{"a": 1, "b": "ok"}\n```'
    assert _extract_json_payload(fenced) == '{"a": 1, "b": "ok"}'

    prose = 'Sure! {"x": [1, 2]} Hope this helps.'
    assert _extract_json_payload(prose) == '{"x": [1, 2]}'


def test_slugify_channel() -> None:
    assert slugify_channel("@My-Channel Name!") == "my-channel_name"
    assert slugify_channel("   ") == "channel"


def test_youtube_ingestor_mocked_and_resumable(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = CheckpointStore(tmp_path / "ingest.sqlite3")
    regime = MarketRegimeSnapshot(
        as_of=date(2025, 2, 10),
        benchmark_price=600.0,
        benchmark_90d_return_pct=7.5,
        vix=15.0,
        regime_label="risk_on",
    )
    provider = InMemoryMarketProvider(regimes={date(2025, 2, 10): regime})
    registry = MarketProviderRegistry()
    registry.register(provider)

    monkeypatch.setattr(
        yt_mod,
        "discover_youtube_videos",
        lambda _url, limit=30: [
            {
                "id": "abc123",
                "title": "Market Update",
                "upload_date": "20250210",
                "duration": 600,
                "channel": "Demo Finance",
            },
            {
                "id": "no_sub",
                "title": "Silent Video",
                "upload_date": "20250211",
                "duration": 120,
            },
        ],
    )

    def fake_transcript(video_id: str, languages: list[str] | None = None):
        del languages
        if video_id == "no_sub":
            return [], "en"
        return [
            TranscriptSegment(start_sec=12.0, duration_sec=4.0, text="NVDA looks strong.")
        ], "en"

    monkeypatch.setattr(yt_mod, "fetch_transcript_segments", fake_transcript)

    ingestor = YouTubeIngestor(store=store, market_registry=registry)
    s1 = ingestor.ingest_url("https://youtube.com/@demo", channel_slug="Demo Finance")
    assert s1.discovered == 2
    assert s1.ingested == 1
    assert s1.skipped_no_transcript == 1
    assert s1.skipped_cached == 0

    videos = store.list_videos("demo_finance")
    assert len(videos) == 1
    assert videos[0].market_regime is not None
    assert videos[0].market_regime.regime_label == "risk_on"

    # Re-running without --force skips cached video cleanly.
    s2 = ingestor.ingest_url("https://youtube.com/@demo", channel_slug="Demo Finance")
    assert s2.ingested == 0
    assert s2.skipped_cached == 1
