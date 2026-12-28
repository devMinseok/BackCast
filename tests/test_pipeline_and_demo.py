"""End-to-end tests for DistillPipeline caching/dry-run, Synthetic Demo, HTML report, and CLI."""

from __future__ import annotations

from typer.testing import CliRunner

from backcast.cli.app import app
from backcast.demo.synthetic import (
    _build_demo_llm,
    _seed_synthetic_videos,
    build_synthetic_market_provider,
    run_synthetic_demo,
)
from backcast.distill import DistillPipeline
from backcast.market.registry import MarketProviderRegistry
from backcast.storage import CheckpointStore, WorkspaceManager


def test_distill_pipeline_dry_run_and_checkpoint_resume(tmp_path) -> None:
    store = CheckpointStore(tmp_path / "bp.sqlite3")
    ws = WorkspaceManager(tmp_path / "ws")
    provider = build_synthetic_market_provider()
    registry = MarketProviderRegistry()
    registry.register(provider)
    _seed_synthetic_videos(store, provider)

    llm = _build_demo_llm()
    pipeline = DistillPipeline(store=store, workspace=ws, llm=llm, market_registry=registry)

    # Dry-run should estimate 2 video extractions + 1 consolidation = 3 calls, zero actual calls.
    est = pipeline.estimate_cost("value_hawk")
    assert est.call_count == 3
    assert est.estimated_input_tokens > 0
    assert len(llm.calls) == 0

    # First run calls LLM 3 times (2 per-video + 1 consolidation).
    persona, claims, summary1 = pipeline.run("value_hawk")
    assert summary1.videos_processed == 2
    assert summary1.videos_from_cache == 0
    assert len(persona.heuristics) == 2
    assert len(claims) == 5
    assert len(llm.calls) == 3

    # Second run reuses both per-video checkpoints and only runs Stage-2 consolidation (+1 call).
    _, _, summary2 = pipeline.run("value_hawk")
    assert summary2.videos_from_cache == 2
    assert len(llm.calls) == 4


def test_synthetic_demo_end_to_end(tmp_path) -> None:
    result = run_synthetic_demo(tmp_path / "demo_ws")

    assert set(result.scorecards.keys()) == {"value_hawk", "macro_pulse"}
    vh_sc = result.scorecards["value_hawk"]
    mp_sc = result.scorecards["macro_pulse"]

    assert vh_sc.verified_claims == 5
    assert mp_sc.verified_claims == 4
    # Strict alpha scoring: Value Hawk's MSFT (+1.8% vs SPY +2.1%, negative alpha) is a miss -> 60% (3/5)
    assert vh_sc.by_horizon[90].hit_rate_pct == 60.0
    # Macro Pulse: 3 hits (NVDA, MSFT, INTC bear), 1 miss (TLT bull) -> 75%
    assert mp_sc.by_horizon[90].hit_rate_pct == 75.0

    # Standalone HTML reports generated and contain grounded SVG + call ledger.
    for slug, rpath in result.report_paths.items():
        assert rpath.exists()
        html = rpath.read_text(encoding="utf-8")
        assert "<svg" in html
        assert "BackCast" in html
        assert slug in html

    # Committee memo with weighted checklist recalculation + Red Team critique.
    assert result.committee_memo_path.exists()
    memo = result.committee_memo_path.read_text(encoding="utf-8")
    assert "Red Team" in memo
    assert "Pre-Mortem" in memo
    # Value Hawk weighted score recomputed accurately: (5*2.5 + 2*2.0 + 5*1.5) / (2.5+2.0+1.5) = 24 / 6 = 4.0
    vh_assess = next(
        a for a in result.committee_report.assessments if a.channel_slug == "value_hawk"
    )
    assert vh_assess.weighted_score == 4.0


def test_cli_demo_providers_and_channels(tmp_path) -> None:
    runner = CliRunner()
    ws_dir = tmp_path / "cli_demo"
    env = {"COLUMNS": "160"}

    res_providers = runner.invoke(app, ["providers", "--workspace", str(ws_dir)], env=env)
    assert res_providers.exit_code == 0
    assert "us_yahoo" in res_providers.stdout

    res_demo = runner.invoke(app, ["demo", "--workspace", str(ws_dir)], env=env)
    assert res_demo.exit_code == 0
    assert "Value Hawk" in res_demo.stdout
    assert "Macro Pulse" in res_demo.stdout

    res_channels = runner.invoke(app, ["channels", "--workspace", str(ws_dir)], env=env)
    assert res_channels.exit_code == 0
    assert "value_hawk" in res_channels.stdout
    assert "macro_pulse" in res_channels.stdout
