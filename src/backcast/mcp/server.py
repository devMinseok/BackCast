"""MCP Server exposing BackCast pipelines to Claude Code, Claude Desktop, and other MCP hosts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from backcast.ingest.triage import DEFAULT_TRIAGE_TOPIC
from backcast.mcp.service import DEFAULT_MCP_EXTRACTOR, BackCastMCPService
from backcast.models import HitMode

SERVER_INSTRUCTIONS = """BackCast MCP Server connects you to local YouTube ingestion, SQLite checkpoints,
real market price backtesting, standalone HTML scorecard generation, and live ticker fundamentals.

Recommended zero-API-key onboarding flow for a new YouTube channel:
1. `scan_channel(url, slug)` to fetch lightweight titles & durations (no transcripts yet).
2. Review the titles yourself to filter out vlogs, promos, Shorts, and low-signal noise, then call `save_triage_decisions`.
3. `ingest_selected_videos(slug, video_ids)` to download transcripts + publish-date market regimes ONLY for kept videos.
4. For each ingested video, call `get_video_transcript(slug, video_id)`, distill heuristics, checklist items, dated claims
   (with exact timestamps & verbatim quotes), and biases, then persist via `save_video_extraction`.
5. Consolidate into a clean playbook via `save_persona_playbook`.
6. Run `verify_channel(slug)` to backtest every historical claim against real prices and generate `report.html`.

For Investment Committee advice on any stock:
1. Call `get_advisory_context(ticker, persona_slugs)` to get live fundamentals, market regime, playbooks, and empirical blind spots.
2. Score every checklist criterion 1-5 grounded in live data, apply calibration warnings, run a Devil's Advocate (-40% pre-mortem),
   and optionally save the memo via `save_committee_memo`.
"""


def create_mcp_server(workspace: Path | None = None) -> MCPServer:
    """Construct and wire all BackCast tools and prompt templates on an MCPServer instance."""
    service = BackCastMCPService(workspace=workspace)
    mcp = MCPServer("BackCast", instructions=SERVER_INSTRUCTIONS)

    @mcp.tool()
    def scan_channel(
        url: str,
        slug: str,
        scan_limit: int = 100,
        min_duration_sec: int = 90,
        since: str | None = None,
    ) -> dict[str, Any]:
        """Scan YouTube channel/playlist metadata (titles, dates, durations) without downloading transcripts."""
        return service.scan_channel(
            url,
            slug,
            scan_limit=scan_limit,
            min_duration_sec=min_duration_sec,
            since=since,
        )

    @mcp.tool()
    def save_triage_decisions(
        slug: str,
        decisions: list[dict[str, Any]],
        topic: str = DEFAULT_TRIAGE_TOPIC,
    ) -> dict[str, Any]:
        """Save your AI triage decisions (keep/skip, category, relevance_score, reason) to SQLite and triage.yaml."""
        return service.save_triage_decisions(slug, decisions, topic=topic)

    @mcp.tool()
    def ingest_selected_videos(
        slug: str,
        video_ids: list[str],
        languages: str = "ko,en",
        market: str = "US",
        attach_regime: bool = True,
        force: bool = False,
    ) -> dict[str, Any]:
        """Download timestamped transcripts and publish-date market regimes (pass market='KR' for Korean channels)."""
        return service.ingest_selected_videos(
            slug,
            video_ids,
            languages=languages,
            market=market,
            attach_regime=attach_regime,
            force=force,
        )

    @mcp.tool()
    def get_ingest_queue_status(slug: str) -> dict[str, Any]:
        """Check remaining triaged videos, 24h fetch quota usage, and exact next auto-resume timestamp."""
        return service.get_ingest_queue_status(slug)

    @mcp.tool()
    def list_channel_videos(
        slug: str,
        only_unextracted: bool = False,
        extractor_tag: str = DEFAULT_MCP_EXTRACTOR,
    ) -> dict[str, Any]:
        """List ingested videos for a channel and whether each video has already been distilled."""
        return service.list_channel_videos(
            slug,
            only_unextracted=only_unextracted,
            extractor_tag=extractor_tag,
        )

    @mcp.tool()
    def get_video_transcript(
        slug: str,
        video_id: str,
        max_chars: int = 28_000,
    ) -> dict[str, Any]:
        """Fetch a video's timestamped [MM:SS] transcript and publish-date market regime snapshot."""
        return service.get_video_transcript(slug, video_id, max_chars=max_chars)

    @mcp.tool()
    def save_video_extraction(
        slug: str,
        video_id: str,
        heuristics: list[dict[str, Any]] | None = None,
        checklist_items: list[dict[str, Any]] | None = None,
        claims: list[dict[str, Any]] | None = None,
        style_observations: list[str] | None = None,
        detected_biases: list[str] | None = None,
        extractor_tag: str = DEFAULT_MCP_EXTRACTOR,
        strict_citations: bool = False,
    ) -> dict[str, Any]:
        """Persist 4-layer extraction (supports stance='conditional' & KR/FX/commodity tickers) and auto-verify all citations against transcript."""
        return service.save_video_extraction(
            slug,
            video_id,
            heuristics=heuristics,
            checklist_items=checklist_items,
            claims=claims,
            style_observations=style_observations,
            detected_biases=detected_biases,
            extractor_tag=extractor_tag,
            strict_citations=strict_citations,
        )

    @mcp.tool()
    def audit_citations(
        slug: str,
        extractor_tag: str = DEFAULT_MCP_EXTRACTOR,
    ) -> dict[str, Any]:
        """Verify all stored extraction quotes and timestamps against actual video transcripts."""
        return service.audit_citations(slug, extractor_tag=extractor_tag)

    @mcp.tool()
    def update_claim_condition(
        slug: str,
        claim_id: str,
        condition_status: str,
        triggered_at: str | None = None,
    ) -> dict[str, Any]:
        """Update a conditional macro claim ('triggered', 'untriggered', 'invalidated') and optional trigger date (YYYY-MM-DD)."""
        return service.update_claim_condition(
            slug,
            claim_id,
            condition_status=condition_status,
            triggered_at=triggered_at,
        )

    @mcp.tool()
    def save_persona_playbook(
        slug: str,
        display_name: str,
        investment_style: str,
        core_philosophy: str,
        tone_notes: str = "",
        known_biases: list[str] | None = None,
        heuristics: list[dict[str, Any]] | None = None,
        checklist: list[dict[str, Any]] | None = None,
        extractor_tag: str = DEFAULT_MCP_EXTRACTOR,
    ) -> dict[str, Any]:
        """Consolidate extracted claims and write editable playbook.md, checklist.yaml, persona.yaml, claims.jsonl."""
        return service.save_persona_playbook(
            slug,
            display_name=display_name,
            investment_style=investment_style,
            core_philosophy=core_philosophy,
            tone_notes=tone_notes,
            known_biases=known_biases,
            heuristics=heuristics,
            checklist=checklist,
            extractor_tag=extractor_tag,
        )

    @mcp.tool()
    def verify_channel(
        slug: str,
        primary_horizon_days: int = 90,
        generate_html_report: bool = True,
        hit_mode: str = "alpha",
        entry_lag_days: int = 1,
        min_sample_size: int = 5,
        use_claim_horizon: bool = True,
    ) -> dict[str, Any]:
        """Backtest historical calls (default: T+1 entry, alpha hit-mode, horizon-matched, min_sample=5) and generate report.html."""
        mode: HitMode = "direction" if hit_mode == "direction" else "alpha"
        return service.verify_channel(
            slug,
            primary_horizon_days=primary_horizon_days,
            generate_html_report=generate_html_report,
            hit_mode=mode,
            entry_lag_days=entry_lag_days,
            min_sample_size=min_sample_size,
            use_claim_horizon=use_claim_horizon,
        )

    @mcp.tool()
    def list_personas() -> dict[str, Any]:
        """List all distilled creator personas and their empirical backtest metrics in this workspace."""
        return service.list_personas()

    @mcp.tool()
    def get_advisory_context(
        ticker: str,
        persona_slugs: list[str],
        market: str = "US",
    ) -> dict[str, Any]:
        """Fetch live ticker fundamentals, current market regime, playbooks, checklists, and blind spots."""
        return service.get_advisory_context(ticker, persona_slugs, market=market)

    @mcp.tool()
    def save_committee_memo(
        ticker: str,
        markdown: str,
        filename: str | None = None,
    ) -> dict[str, Any]:
        """Save a finished Investment Committee markdown memo into workspace/memos/."""
        return service.save_committee_memo(ticker, markdown, filename=filename)

    @mcp.prompt(
        name="onboard-channel",
        description="End-to-end zero-API-key workflow to triage, ingest, distill, and backtest a YouTube investing channel.",
    )
    def onboard_channel_prompt(
        url: str,
        slug: str,
        topic: str = DEFAULT_TRIAGE_TOPIC,
        limit: int = 12,
    ) -> str:
        return (
            f"Onboard the YouTube investing channel `{url}` as local persona slug `{slug}` using BackCast MCP tools:\n"
            f"1. Call `scan_channel(url='{url}', slug='{slug}', scan_limit=100, min_duration_sec=90)`.\n"
            f"2. Filter the returned titles for focus topic: '{topic}'. Select up to {limit} highest-signal videos "
            "(skip vlogs, promos, giveaways, generic news recaps) and call `save_triage_decisions`.\n"
            f"3. Call `ingest_selected_videos(slug='{slug}', video_ids=[...], languages='ko,en')`.\n"
            f"4. Call `list_channel_videos(slug='{slug}', only_unextracted=True)`. For each video, call "
            "`get_video_transcript`, extract citation-grounded heuristics, checklist items, dated directional calls "
            "(with canonical US/global ticker symbols where applicable, catalysts, and invalidation conditions), "
            "and biases, then call `save_video_extraction`.\n"
            f"5. Synthesize a crisp consolidated persona via `save_persona_playbook(slug='{slug}', ...)`.\n"
            f"6. Call `verify_channel(slug='{slug}', primary_horizon_days=90, generate_html_report=True)` and report "
            "the hit rate, alpha, observed blind spots, and path to `report.html`."
        )

    @mcp.prompt(
        name="ic-review",
        description="Convene a calibrated multi-persona Investment Committee + Devil's Advocate review on a ticker.",
    )
    def ic_review_prompt(ticker: str, persona_slugs: str) -> str:
        slugs = [s.strip() for s in persona_slugs.split(",") if s.strip()]
        return (
            f"Convene a BackCast Investment Committee review for `{ticker.upper()}` using personas `{slugs}`:\n"
            f"1. Call `get_advisory_context(ticker='{ticker.upper()}', persona_slugs={slugs})`.\n"
            "2. For each persona, score every checklist item 1-5 grounded strictly in the live fundamentals snapshot, "
            "compute the weighted score accurately, cite relevant distilled heuristics, and highlight empirical "
            "calibration warnings from the backtest scorecard.\n"
            "3. Run an independent Devil's Advocate (Red Team) critique with hidden assumptions, disconfirming KPIs, "
            "and a concrete -40% 12-month pre-mortem.\n"
            "4. Synthesize agreements, divergences, and a pre-trade verification checklist, then save it with "
            "`save_committee_memo`."
        )

    return mcp
