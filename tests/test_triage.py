"""Tests for AI video triage (prefilter, batch classification, SQLite cache, workspace audit)."""

from __future__ import annotations

from datetime import date

from backcast.ingest.triage import VideoTriageEngine
from backcast.llm.mock import MockLLMClient
from backcast.models import TriageBatchResult, TriageDecision, VideoCandidate
from backcast.storage import CheckpointStore, WorkspaceManager


def _sample_candidates() -> list[VideoCandidate]:
    return [
        VideoCandidate(
            video_id="short_1",
            title="Quick market reaction #shorts",
            url="https://www.youtube.com/watch?v=short_1",
            published_at=date(2025, 3, 1),
            duration_sec=45,
        ),
        VideoCandidate(
            video_id="old_1",
            title="2020 Crash Review",
            url="https://www.youtube.com/watch?v=old_1",
            published_at=date(2020, 4, 1),
            duration_sec=900,
        ),
        VideoCandidate(
            video_id="nvda_deep",
            title="NVDA Valuation & Capex Cycle Deep Dive",
            url="https://www.youtube.com/watch?v=nvda_deep",
            published_at=date(2025, 3, 10),
            duration_sec=1100,
        ),
        VideoCandidate(
            video_id="vlog_1",
            title="My Desk Setup & Channel 100k Q&A",
            url="https://www.youtube.com/watch?v=vlog_1",
            published_at=date(2025, 3, 12),
            duration_sec=850,
        ),
        VideoCandidate(
            video_id="macro_1",
            title="Fed Liquidity & Semiconductor Earnings Framework",
            url="https://www.youtube.com/watch?v=macro_1",
            published_at=date(2025, 3, 15),
            duration_sec=1300,
        ),
    ]


def _mock_triage_llm() -> MockLLMClient:
    def handler(_sys: str, user: str) -> TriageBatchResult:
        decisions: list[TriageDecision] = []
        if "nvda_deep" in user:
            decisions.append(
                TriageDecision(
                    video_id="nvda_deep",
                    decision="keep",
                    category="stock_analysis",
                    relevance_score=0.95,
                    reason="Concrete valuation and semiconductor capex cycle thesis.",
                )
            )
        if "vlog_1" in user:
            decisions.append(
                TriageDecision(
                    video_id="vlog_1",
                    decision="skip",
                    category="vlog_promo",
                    relevance_score=0.08,
                    reason="Personal desk setup and channel Q&A banter.",
                )
            )
        if "macro_1" in user:
            decisions.append(
                TriageDecision(
                    video_id="macro_1",
                    decision="keep",
                    category="macro_outlook",
                    relevance_score=0.82,
                    reason="Macro liquidity and earnings framework directly relevant.",
                )
            )
        return TriageBatchResult(decisions=decisions)

    client = MockLLMClient(model="mock/triage-v1")
    client.register(TriageBatchResult, handler)
    return client


def test_ai_triage_prefilter_batching_cache_and_workspace_roundtrip(tmp_path) -> None:
    store = CheckpointStore(tmp_path / "triage.sqlite3")
    ws = WorkspaceManager(tmp_path / "ws")
    llm = _mock_triage_llm()

    engine = VideoTriageEngine(store=store, llm=llm, batch_size=2)
    candidates = _sample_candidates()

    # Dry-run estimates only non-hard-filtered videos (3 eligible -> 2 batches of size 2).
    est = engine.estimate_cost(
        "test_ch",
        candidates,
        min_duration_sec=90,
        since=date(2024, 1, 1),
    )
    assert est.call_count == 2
    assert len(llm.calls) == 0

    # First run: short_1 and old_1 are hard-filtered; 3 go to AI across 2 batches.
    kept, decisions, summary = engine.triage(
        "test_ch",
        candidates,
        min_relevance=0.6,
        min_duration_sec=90,
        since=date(2024, 1, 1),
    )
    assert summary.scanned == 5
    assert summary.hard_filtered == 2
    assert summary.evaluated_by_ai == 3
    assert summary.from_cache == 0
    assert [c.video_id for c in kept] == ["nvda_deep", "macro_1"]
    assert len(decisions) == 5
    assert len(llm.calls) == 2

    # Save audit YAML & reload kept candidates cleanly for `--from-triage`.
    triage_file = ws.save_triage("test_ch", candidates, decisions)
    assert triage_file.exists()
    reloaded_kept = ws.load_triage_kept_candidates("test_ch")
    assert [c.video_id for c in reloaded_kept] == ["nvda_deep", "macro_1"]

    # Second run reuses SQLite triage cache with zero additional LLM calls, and respects max_keep cap.
    kept_top1, _, summary2 = engine.triage(
        "test_ch",
        candidates,
        min_relevance=0.6,
        max_keep=1,
        min_duration_sec=90,
        since=date(2024, 1, 1),
    )
    assert summary2.from_cache == 3
    assert summary2.evaluated_by_ai == 0
    assert len(llm.calls) == 2
    assert [c.video_id for c in kept_top1] == ["nvda_deep"]
