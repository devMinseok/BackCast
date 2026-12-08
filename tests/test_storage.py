"""Unit tests for SQLite CheckpointStore and human-in-the-loop WorkspaceManager."""

from __future__ import annotations

from datetime import date

import yaml

from backcast.models import (
    ChecklistItem,
    Citation,
    DatedClaim,
    Heuristic,
    PersonaProfile,
    TranscriptSegment,
    VideoExtractionResult,
    VideoRecord,
)
from backcast.storage import CheckpointStore, WorkspaceManager


def test_checkpoint_store_idempotency(tmp_path) -> None:
    store = CheckpointStore(tmp_path / "test.sqlite3")
    video = VideoRecord(
        video_id="vid_001",
        channel_slug="alpha_ch",
        title="Test Video",
        published_at=date(2025, 2, 1),
        url="https://www.youtube.com/watch?v=vid_001",
        transcript=[TranscriptSegment(start_sec=10.0, duration_sec=5.0, text="Buy quality.")],
    )
    store.save_video(video)
    store.save_video(video)  # idempotent upsert
    assert store.has_video("alpha_ch", "vid_001")
    assert len(store.list_videos("alpha_ch")) == 1
    assert store.list_channels() == ["alpha_ch"]

    ext = VideoExtractionResult(style_observations=["Data-driven"])
    store.save_extraction("alpha_ch", "vid_001", "mock/model", ext)
    loaded = store.get_extraction("alpha_ch", "vid_001", "mock/model")
    assert loaded is not None
    assert loaded.style_observations == ["Data-driven"]
    assert store.get_extraction("alpha_ch", "vid_001", "other/model") is None


def test_workspace_human_editable_checklist_override(tmp_path) -> None:
    ws = WorkspaceManager(tmp_path / "ws")
    cite = Citation(video_id="v1", timestamp_sec=42, quote="FCF matters.")
    persona = PersonaProfile(
        channel_slug="test_ch",
        display_name="Test Creator",
        investment_style="Value",
        core_philosophy="Focus on FCF.",
        heuristics=[
            Heuristic(
                id="H1",
                rule="Check FCF",
                condition="Always",
                action="Filter negative FCF",
                rationale="Cash is real",
                citations=[cite],
            )
        ],
        checklist=[
            ChecklistItem(
                id="CK1",
                category="financials",
                criterion="FCF Margin",
                weight=1.0,
                bullish_signal=">20%",
                red_flag="<0%",
                citations=[cite],
            )
        ],
    )

    paths = ws.save_persona(persona)
    assert paths["playbook"].exists()
    assert "v1@42s" in paths["playbook"].read_text(encoding="utf-8")

    # Simulate user manually editing checklist.yaml to increase CK1 weight to 3.0.
    cl_raw = yaml.safe_load(paths["checklist"].read_text(encoding="utf-8"))
    cl_raw[0]["weight"] = 3.0
    paths["checklist"].write_text(yaml.safe_dump(cl_raw), encoding="utf-8")

    reloaded = ws.load_persona("test_ch")
    assert reloaded.checklist[0].weight == 3.0

    # Claims JSONL round-trip.
    claim = DatedClaim(
        id="cl_1",
        channel_slug="test_ch",
        video_id="v1",
        published_at=date(2025, 1, 10),
        raw_mention="MSFT",
        ticker="MSFT",
        stance="bullish",
        thesis="Strong moat.",
        citation=cite,
    )
    ws.save_claims("test_ch", [claim])
    loaded_claims = ws.load_claims("test_ch")
    assert len(loaded_claims) == 1
    assert loaded_claims[0].ticker == "MSFT"
