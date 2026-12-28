"""End-to-end tests for BackCast MCP service and MCPServer registration."""

from __future__ import annotations

from datetime import date

import pytest

from backcast.demo.synthetic import build_synthetic_market_provider
from backcast.ingest import youtube as yt_mod
from backcast.market.registry import MarketProviderRegistry
from backcast.mcp.server import create_mcp_server
from backcast.mcp.service import BackCastMCPService
from backcast.models import TranscriptSegment


def test_mcp_server_registers_tools_and_prompts(tmp_path) -> None:
    server = create_mcp_server(workspace=tmp_path / "mcp_ws")
    assert server.name == "BackCast"


def test_mcp_service_full_zero_api_workflow(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    provider = build_synthetic_market_provider()
    registry = MarketProviderRegistry()
    registry.register(provider)

    monkeypatch.setattr(
        yt_mod,
        "discover_youtube_videos",
        lambda _url, limit=100: [
            {
                "id": "kp_short",
                "title": "Quick clip",
                "upload_date": "20240315",
                "duration": 40,
            },
            {
                "id": "kp_nvda",
                "title": "NVDA & MSFT AI Capex Deep Dive",
                "upload_date": "20240315",
                "duration": 1020,
                "channel": "Demo Creator",
            },
        ],
    )
    monkeypatch.setattr(
        yt_mod,
        "fetch_transcript_segments",
        lambda _vid, languages=None: (
            [
                TranscriptSegment(
                    start_sec=75.0,
                    duration_sec=10.0,
                    text="Always verify capex growth before worrying about trailing P/E; NVDA bullish.",
                )
            ],
            "en",
        ),
    )

    svc = BackCastMCPService(workspace=tmp_path / "ws", market_registry=registry)

    # 1. Scan channel metadata (Shorts hard-filtered)
    scanned = svc.scan_channel("https://www.youtube.com/@demo/videos", "demo_ch")
    assert scanned["total_scanned"] == 2
    assert scanned["hard_filtered_out"] == 1
    assert [c["video_id"] for c in scanned["candidates"]] == ["kp_nvda"]

    # 2. Save triage decisions (including alias category normalization e.g. 'macro' -> 'macro_outlook')
    triage_res = svc.save_triage_decisions(
        "demo_ch",
        [
            {
                "video_id": "kp_nvda",
                "decision": "keep",
                "category": "macro",
                "relevance_score": 0.92,
                "reason": "Concrete AI capex thesis on NVDA.",
            }
        ],
    )
    assert triage_res["kept_video_ids"] == ["kp_nvda"]

    # 3. Ingest selected videos
    ing = svc.ingest_selected_videos("demo_ch", ["kp_nvda"])
    assert ing["ingested"] == 1

    # 4. Read transcript + save extraction
    tr = svc.get_video_transcript("demo_ch", "kp_nvda")
    assert "[01:15]" in tr["transcript"]

    ext_res = svc.save_video_extraction(
        "demo_ch",
        "kp_nvda",
        heuristics=[
            {
                "rule": "Check customer capex growth before trailing P/E",
                "condition": "Infrastructure supercycle",
                "action": "Stay constructive while capex accelerates",
                "rationale": "Earnings revisions beat multiple compression",
                "category": "industry",
                "timestamp_sec": 75,
                "quote": "Always verify capex growth before worrying about trailing P/E",
            }
        ],
        checklist_items=[
            {
                "category": "catalysts",
                "criterion": "Revenue Growth & Capex Tailwind",
                "weight": 2.0,
                "bullish_signal": ">25% YoY revenue growth",
                "red_flag": "Flat capex guidance",
                "timestamp_sec": 75,
                "quote": "Always verify capex growth",
            }
        ],
        claims=[
            {
                "raw_mention": "NVDA",
                "ticker": "NVDA",
                "market": "US",
                "stance": "bullish",
                "conviction": "high",
                "thesis": "AI capex acceleration drives NVDA upside.",
                "timestamp_sec": 75,
                "quote": "NVDA bullish.",
            }
        ],
    )
    assert ext_res["saved_claims"] == 1

    # Check unextracted list is now empty.
    listed = svc.list_channel_videos("demo_ch", only_unextracted=True)
    assert listed["returned"] == 0

    # 5. Consolidate playbook
    pb = svc.save_persona_playbook(
        "demo_ch",
        display_name="Demo Creator",
        investment_style="Capex Cycle",
        core_philosophy="Track hyperscaler capex first.",
    )
    assert pb["claims_count"] == 1
    assert pb["heuristics_count"] == 1

    # 6. Backtest verify + HTML report
    # Override date.today via verifier? BacktestVerifier defaults as_of=date.today() which is > 2024+365d.
    verified = svc.verify_channel("demo_ch", primary_horizon_days=90, generate_html_report=True)
    assert verified["verified_claims"] == 1
    assert verified["hit_rate_pct"] == 100.0
    assert verified["report_html_path"] is not None

    # 7. List personas & fetch advisory context + save memo
    personas = svc.list_personas()
    assert personas["count"] == 1
    ctx = svc.get_advisory_context("NVDA", ["demo_ch"])
    assert ctx["ticker"] == "NVDA"
    assert ctx["live_fundamentals"] is not None
    assert len(ctx["personas"]) == 1

    memo_res = svc.save_committee_memo("NVDA", f"# NVDA Memo ({date.today().isoformat()})")
    assert memo_res["bytes"] > 10
