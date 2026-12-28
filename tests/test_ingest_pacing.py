"""YouTube blocks IPs that call too often: ingestion must be slow, capped, and stop on a block."""

from __future__ import annotations

from datetime import date

import pytest
from youtube_transcript_api import IpBlocked, TranscriptsDisabled

from backcast.ingest import youtube as yt_mod
from backcast.ingest.youtube import FetchPolicy, YouTubeIngestor
from backcast.market.registry import MarketProviderRegistry
from backcast.models import TranscriptSegment, VideoCandidate
from backcast.storage import CheckpointStore

SEGMENTS = [TranscriptSegment(start_sec=0.0, duration_sec=1.0, text="hello")]


def _cands(n: int, *, dated: bool = True, prefix: str = "v") -> list[VideoCandidate]:
    return [
        VideoCandidate(
            video_id=f"{prefix}{i}",
            title=f"t{i}",
            url=f"https://youtu.be/{prefix}{i}",
            published_at=date(2025, 1, 2) if dated else None,
        )
        for i in range(n)
    ]


@pytest.fixture
def store(tmp_path) -> CheckpointStore:
    return CheckpointStore(tmp_path / "s.sqlite3")


@pytest.fixture
def fetched(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []

    def fake(video_id: str, languages=None):
        calls.append(video_id)
        return SEGMENTS, "ko"

    monkeypatch.setattr(yt_mod, "fetch_transcript_segments", fake)
    return calls


def _run(store, cands, **policy):
    ingestor = YouTubeIngestor(store, MarketProviderRegistry(), policy=FetchPolicy(**policy))
    return ingestor.ingest_candidates(cands, channel_slug="c", attach_regime=False)


def test_waits_between_videos_even_across_runs(store, fetched, sleeps) -> None:
    _run(store, _cands(2), min_delay_sec=60, max_delay_sec=120)
    _run(store, _cands(1, prefix="w"), min_delay_sec=60, max_delay_sec=120)
    assert len(fetched) == 3
    assert len(sleeps) == 2
    assert all(50 < s <= 120 for s in sleeps)


def test_cached_videos_do_not_wait_or_count(store, fetched, sleeps) -> None:
    _run(store, _cands(1))
    again = _run(store, _cands(1), daily_limit=1)
    assert again.skipped_cached == 1 and again.stopped_reason is None
    assert fetched == ["v0"] and sleeps == []


def test_daily_limit_holds_across_runs(store, fetched) -> None:
    first = _run(store, _cands(5), daily_limit=3)
    assert first.ingested == 3 and "daily limit" in first.stopped_reason
    second = _run(store, _cands(5), daily_limit=3)
    assert second.ingested == 0 and len(fetched) == 3


def test_block_stops_at_once_and_cools_down(store, monkeypatch) -> None:
    calls: list[str] = []

    def blocked(video_id: str, languages=None):
        calls.append(video_id)
        raise IpBlocked(video_id)

    monkeypatch.setattr(yt_mod, "fetch_transcript_segments", blocked)
    first = _run(store, _cands(5))
    assert calls == ["v0"] and "blocked" in first.stopped_reason
    assert first.skipped_no_transcript == 0
    second = _run(store, _cands(5))
    assert calls == ["v0"] and "blocked" in second.stopped_reason


class _Page:
    """Stands in for the watch page the transcript library opens."""

    def __init__(self, text: str) -> None:
        self.text = text


def _fake_library(monkeypatch, html: str) -> None:
    class Api:
        def __init__(self, http_client=None) -> None:
            self.http = http_client

        def fetch(self, video_id, languages):
            for hook in self.http.hooks["response"]:
                hook(_Page(html))
            return [{"text": "hello", "start": 0.0, "duration": 1.0}]

    monkeypatch.setattr("youtube_transcript_api.YouTubeTranscriptApi", Api)


def test_date_comes_from_the_transcript_page_without_extra_requests(store, monkeypatch) -> None:
    _fake_library(monkeypatch, '{"publishDate":"2025-03-04T23:30:00-08:00"}')
    s = _run(store, _cands(1, dated=False))
    assert s.ingested == 1
    assert store.list_videos("c")[0].published_at == date(2025, 3, 5)  # UTC


def test_unknown_date_is_skipped_not_saved_as_today(store, monkeypatch) -> None:
    _fake_library(monkeypatch, "<html></html>")
    s = _run(store, _cands(1, dated=False))
    assert s.ingested == 0 and s.skipped_no_date == 1
    assert store.list_videos("c") == []


def test_disabled_transcript_is_not_a_block(store, monkeypatch) -> None:
    def disabled(video_id: str, languages=None):
        raise TranscriptsDisabled(video_id)

    monkeypatch.setattr(yt_mod, "fetch_transcript_segments", disabled)
    s = _run(store, _cands(2))
    assert s.skipped_no_transcript == 2 and s.stopped_reason is None
