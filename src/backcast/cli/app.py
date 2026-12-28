"""Typer + Rich CLI entrypoint for BackCast."""

from __future__ import annotations

import webbrowser
from datetime import date
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from backcast import __version__
from backcast.advise.committee import InvestmentCommitteeEngine, render_committee_markdown
from backcast.config import BackCastSettings
from backcast.demo.synthetic import run_synthetic_demo
from backcast.distill.pipeline import DistillPipeline
from backcast.ingest.triage import DEFAULT_TRIAGE_TOPIC, VideoTriageEngine
from backcast.ingest.youtube import YouTubeIngestor, slugify_channel
from backcast.llm.litellm_client import LiteLLMClient
from backcast.market.registry import MarketProviderRegistry
from backcast.report.html import render_scorecard_html
from backcast.storage.checkpoint import CheckpointStore
from backcast.storage.workspace import WorkspaceManager
from backcast.verify.backtester import BacktestVerifier

app = typer.Typer(
    name="backcast",
    help="Distill investment mental models from YouTube creators, backtest historical calls, and run calibrated investment committees.",
    no_args_is_help=True,
)
console = Console()


def _load_runtime(
    workspace: Path | None = None,
    model: str | None = None,
) -> tuple[BackCastSettings, CheckpointStore, WorkspaceManager, MarketProviderRegistry]:
    settings = BackCastSettings.load(workspace=workspace, llm_model=model)
    store = CheckpointStore(settings.db_path)
    ws = WorkspaceManager(settings.workspace)
    registry = MarketProviderRegistry.create_default(cache=store)
    return settings, store, ws, registry


@app.command()
def version() -> None:
    """Print the installed BackCast version."""
    console.print(f"BackCast v{__version__}")


@app.command()
def providers(
    workspace: Annotated[
        Path | None, typer.Option("--workspace", "-w", help="Local workspace path.")
    ] = None,
) -> None:
    """List registered MarketDataProvider plugins (built-in and entry-point extensions)."""
    _, _, _, registry = _load_runtime(workspace=workspace)
    table = Table(title="Registered Market Data Providers")
    table.add_column("Provider Name", style="cyan", no_wrap=True)
    table.add_column("Markets", style="green")
    table.add_column("Default Benchmark")
    for p in registry.providers():
        markets = sorted(p.supported_markets)
        bench = ", ".join(f"{m}:{p.get_benchmark_symbol(m)}" for m in markets)
        table.add_row(p.name, ", ".join(markets), bench)
    console.print(table)


@app.command()
def channels(
    workspace: Annotated[
        Path | None, typer.Option("--workspace", "-w", help="Local workspace path.")
    ] = None,
) -> None:
    """List ingested channels and artifact status in the local workspace."""
    _, store, ws, _ = _load_runtime(workspace=workspace)
    slugs = store.list_channels()
    if not slugs:
        console.print(
            "[yellow]No channels ingested yet. Try `backcast demo` or `backcast ingest`.[/yellow]"
        )
        return

    table = Table(title="Local Workspace Channels")
    table.add_column("Slug", style="cyan")
    table.add_column("Videos", justify="right")
    table.add_column("Playbook")
    table.add_column("Claims", justify="right")
    table.add_column("Scorecard")

    for slug in slugs:
        v_count = len(store.list_videos(slug))
        c_count = len(ws.load_claims(slug))
        has_pb = (ws.channel_dir(slug) / "playbook.md").exists()
        sc = ws.load_scorecard(slug)
        sc_text = (
            f"{sc.by_horizon[sc.primary_horizon_days].hit_rate_pct:.1f}% ({sc.verified_claims} verified)"
            if sc
            and sc.by_horizon.get(sc.primary_horizon_days)
            and sc.by_horizon[sc.primary_horizon_days].hit_rate_pct is not None
            else ("generated" if sc else "-")
        )
        table.add_row(slug, str(v_count), "ready" if has_pb else "-", str(c_count), sc_text)
    console.print(table)


@app.command()
def demo(
    workspace: Annotated[
        Path,
        typer.Option("--workspace", "-w", help="Output directory for synthetic demo artifacts."),
    ] = Path("./workspace/demo"),
    open_report: Annotated[
        bool,
        typer.Option(
            "--open", help="Open the generated HTML scorecard report in your default browser."
        ),
    ] = False,
) -> None:
    """Run an offline, zero-API-key end-to-end demo with synthetic creators & market data."""
    with console.status("[bold cyan]Running BackCast synthetic end-to-end demo...[/bold cyan]"):
        result = run_synthetic_demo(workspace)

    table = Table(title="Synthetic Creator Scorecards (90d Primary Horizon)")
    table.add_column("Persona", style="cyan")
    table.add_column("Verified Calls", justify="right")
    table.add_column("90d Hit Rate", justify="right")
    table.add_column("90d Avg Alpha", justify="right")
    table.add_column("HTML Report")

    for slug, sc in result.scorecards.items():
        primary = sc.by_horizon.get(sc.primary_horizon_days)
        hit = (
            f"{primary.hit_rate_pct:.1f}%"
            if primary and primary.hit_rate_pct is not None
            else "N/A"
        )
        alpha = (
            f"{primary.avg_alpha_pct:+.2f}%"
            if primary and primary.avg_alpha_pct is not None
            else "N/A"
        )
        table.add_row(
            sc.display_name, str(sc.verified_claims), hit, alpha, str(result.report_paths[slug])
        )

    console.print(table)
    console.print(
        Panel(
            f"[bold]Committee Memo (NVDA):[/bold] {result.committee_memo_path}\n\n"
            f"{result.committee_report.synthesis}",
            title="Synthetic Investment Committee Synthesis",
            border_style="green",
        )
    )

    if open_report and result.report_paths:
        first_report = next(iter(result.report_paths.values()))
        webbrowser.open(first_report.resolve().as_uri())


@app.command()
def triage(
    url: Annotated[str, typer.Argument(help="YouTube channel or playlist URL to scan.")],
    slug: Annotated[
        str, typer.Option("--slug", "-s", help="Local channel identifier (e.g. macro_guru).")
    ],
    scan_limit: Annotated[
        int,
        typer.Option("--scan-limit", min=1, max=1000, help="Max video metadata entries to scan."),
    ] = 150,
    limit: Annotated[
        int | None,
        typer.Option(
            "--limit", "-n", min=1, max=500, help="Optional cap on kept high-signal videos."
        ),
    ] = 30,
    topic: Annotated[
        str,
        typer.Option("--topic", "-t", help="Investing focus used by AI to filter relevant videos."),
    ] = DEFAULT_TRIAGE_TOPIC,
    min_relevance: Annotated[
        float,
        typer.Option(
            "--min-relevance", min=0.0, max=1.0, help="Minimum AI relevance score to keep."
        ),
    ] = 0.6,
    min_duration: Annotated[
        int,
        typer.Option(
            "--min-duration", min=0, help="Minimum video length in seconds (filters Shorts)."
        ),
    ] = 90,
    since: Annotated[
        str | None,
        typer.Option("--since", help="Only keep videos published on/after YYYY-MM-DD."),
    ] = None,
    model: Annotated[
        str | None, typer.Option("--model", help="LiteLLM model string (overrides config).")
    ] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Estimate AI triage cost without calling the LLM.")
    ] = False,
    force: Annotated[
        bool, typer.Option("--force", help="Ignore cached AI triage decisions.")
    ] = False,
    workspace: Annotated[
        Path | None, typer.Option("--workspace", "-w", help="Local workspace path.")
    ] = None,
) -> None:
    """Scan channel metadata and let AI select only relevant investing videos before ingestion."""
    settings, store, ws, registry = _load_runtime(workspace=workspace, model=model)
    norm_slug = slugify_channel(slug)
    since_date = date.fromisoformat(since) if since else None

    ingestor = YouTubeIngestor(store=store, market_registry=registry)
    with console.status(
        f"[bold cyan]Scanning up to {scan_limit} video titles for '{norm_slug}'..."
    ):
        candidates = ingestor.scan_candidates(url, scan_limit=scan_limit)

    llm = LiteLLMClient(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        max_retries=settings.llm_max_retries,
    )
    engine = VideoTriageEngine(store=store, llm=llm)

    if dry_run:
        est = engine.estimate_cost(
            norm_slug,
            candidates,
            topic=topic,
            min_duration_sec=min_duration,
            since=since_date,
            force=force,
        )
        console.print(
            Panel(
                f"Scanned Candidates: {len(candidates)}\n"
                f"Model: [cyan]{est.model}[/cyan]\n"
                f"Batched AI Calls: {est.call_count}\n"
                f"Estimated Input Tokens: {est.estimated_input_tokens:,}\n"
                f"Approximate Cost: [bold yellow]~${est.estimated_cost_usd:.4f} USD[/bold yellow]",
                title="AI Triage Dry-Run",
                border_style="yellow",
            )
        )
        return

    with console.status(
        f"[bold cyan]AI triaging {len(candidates)} candidate(s) with {settings.llm_model}..."
    ):
        kept, decisions, summary = engine.triage(
            norm_slug,
            candidates,
            topic=topic,
            min_relevance=min_relevance,
            max_keep=limit,
            min_duration_sec=min_duration,
            since=since_date,
            force=force,
        )
        triage_path = ws.save_triage(norm_slug, candidates, decisions)

    cand_map = {c.video_id: c for c in candidates}
    table = Table(title=f"AI Triage Results — {norm_slug} (Kept {summary.kept}/{summary.scanned})")
    table.add_column("Decision", no_wrap=True)
    table.add_column("Score", justify="right")
    table.add_column("Category", style="cyan")
    table.add_column("Title")
    table.add_column("Reason")

    for d in decisions[:25]:
        c = cand_map.get(d.video_id)
        badge = "[green]KEEP[/green]" if d.decision == "keep" else "[dim]SKIP[/dim]"
        title_str = c.title if c else d.video_id
        table.add_row(
            badge,
            f"{d.relevance_score:.2f}",
            d.category,
            (title_str[:52] + "..." if len(title_str) > 55 else title_str),
            d.reason,
        )
    console.print(table)
    console.print(
        Panel(
            f"Scanned: {summary.scanned} | Hard-filtered: {summary.hard_filtered} | "
            f"AI-evaluated: {summary.evaluated_by_ai} (cached: {summary.from_cache})\n"
            f"Kept: [green]{len(kept)}[/green] | Skipped: {summary.skipped}\n"
            f"Audit File: [green]{triage_path}[/green]\n"
            f"Next step: [cyan]backcast ingest --slug {norm_slug} --from-triage[/cyan]",
            title="AI Triage Complete",
            border_style="green",
        )
    )


@app.command()
def ingest(
    url: Annotated[
        str | None,
        typer.Argument(help="YouTube channel, playlist, or video URL (omit with --from-triage)."),
    ] = None,
    slug: Annotated[
        str, typer.Option("--slug", "-s", help="Local channel identifier (e.g. macro_guru).")
    ] = "",
    limit: Annotated[
        int, typer.Option("--limit", "-n", min=1, max=500, help="Max videos to ingest.")
    ] = 30,
    ai_triage: Annotated[
        bool,
        typer.Option(
            "--triage",
            help="Run AI video triage on channel metadata first to ingest only relevant videos.",
        ),
    ] = False,
    from_triage: Annotated[
        bool,
        typer.Option(
            "--from-triage",
            help="Ingest only videos marked 'keep' in workspace/channels/<slug>/triage.yaml.",
        ),
    ] = False,
    scan_limit: Annotated[
        int,
        typer.Option(
            "--scan-limit",
            min=1,
            max=1000,
            help="With --triage: how many channel videos to scan before AI filtering.",
        ),
    ] = 150,
    topic: Annotated[
        str,
        typer.Option("--topic", "-t", help="With --triage: investing focus for AI selection."),
    ] = DEFAULT_TRIAGE_TOPIC,
    min_relevance: Annotated[
        float,
        typer.Option(
            "--min-relevance", min=0.0, max=1.0, help="With --triage: min AI relevance score."
        ),
    ] = 0.6,
    min_duration: Annotated[
        int,
        typer.Option("--min-duration", min=0, help="With --triage: min video duration in seconds."),
    ] = 90,
    model: Annotated[
        str | None, typer.Option("--model", help="LiteLLM model string (for --triage).")
    ] = None,
    market: Annotated[
        str, typer.Option("--market", "-m", help="Market code for publish-date regime snapshot.")
    ] = "US",
    languages: Annotated[
        str, typer.Option("--lang", help="Comma-separated transcript language priority.")
    ] = "en,ko",
    attach_regime: Annotated[
        bool, typer.Option("--regime/--no-regime", help="Tag publish-date market regime.")
    ] = True,
    force: Annotated[
        bool, typer.Option("--force", help="Re-fetch videos already in SQLite cache.")
    ] = False,
    auto_resume: Annotated[
        bool,
        typer.Option(
            "--auto-resume",
            help="Automatically sleep across 24h daily cap / cooldown windows until queue finishes.",
        ),
    ] = False,
    workspace: Annotated[
        Path | None, typer.Option("--workspace", "-w", help="Local workspace path.")
    ] = None,
) -> None:
    """Ingest YouTube transcripts & publish-date market regimes into the local SQLite store."""
    if not slug.strip():
        raise typer.BadParameter("--slug is required.")
    if not from_triage and not url:
        raise typer.BadParameter("Provide a YouTube URL or pass --from-triage.")

    settings, store, ws, registry = _load_runtime(workspace=workspace, model=model)
    norm_slug = slugify_channel(slug)
    ingestor = YouTubeIngestor(store=store, market_registry=registry, default_market=market)
    lang_list = [x.strip() for x in languages.split(",") if x.strip()]

    if from_triage:
        kept = ws.load_triage_kept_candidates(norm_slug)[:limit]
        with console.status(
            f"[bold cyan]Ingesting {len(kept)} triaged video(s) for '{norm_slug}'..."
        ):
            summary = ingestor.ingest_candidates(
                kept,
                channel_slug=norm_slug,
                languages=lang_list,
                attach_regime=attach_regime,
                force=force,
                auto_resume=auto_resume,
            )
    elif ai_triage:
        assert url is not None
        with console.status(
            f"[bold cyan]Scanning up to {scan_limit} titles & running AI triage for '{norm_slug}'..."
        ):
            candidates = ingestor.scan_candidates(url, scan_limit=scan_limit)
            llm = LiteLLMClient(
                model=settings.llm_model,
                temperature=settings.llm_temperature,
                max_retries=settings.llm_max_retries,
            )
            triage_engine = VideoTriageEngine(store=store, llm=llm)
            kept, decisions, t_sum = triage_engine.triage(
                norm_slug,
                candidates,
                topic=topic,
                min_relevance=min_relevance,
                max_keep=limit,
                min_duration_sec=min_duration,
                force=force,
            )
            ws.save_triage(norm_slug, candidates, decisions)
            summary = ingestor.ingest_candidates(
                kept,
                channel_slug=norm_slug,
                languages=lang_list,
                attach_regime=attach_regime,
                force=force,
            )
        console.print(
            f"[dim]AI Triage kept {t_sum.kept}/{t_sum.scanned} videos "
            f"(hard-filtered: {t_sum.hard_filtered}, cached: {t_sum.from_cache}).[/dim]"
        )
    else:
        assert url is not None
        with console.status(f"[bold cyan]Ingesting up to {limit} video(s) for '{norm_slug}'..."):
            summary = ingestor.ingest_url(
                url,
                channel_slug=norm_slug,
                limit=limit,
                languages=lang_list,
                attach_regime=attach_regime,
                force=force,
            )

    console.print(
        Panel(
            f"Channel: [cyan]{summary.channel_slug}[/cyan]\n"
            f"Selected/Discovered: {summary.discovered} | Ingested: [green]{summary.ingested}[/green] | "
            f"Cached: {summary.skipped_cached} | No Transcript: {summary.skipped_no_transcript}",
            title="Ingest Complete",
            border_style="cyan",
        )
    )
    if summary.stopped_reason:
        next_note = (
            f" Next slot: {summary.next_available_at.isoformat()}."
            if summary.next_available_at
            else ""
        )
        console.print(
            f"[yellow]Stopped early: {summary.stopped_reason}.{next_note} "
            "Re-run with --from-triage --auto-resume to continue automatically.[/yellow]"
        )


@app.command()
def distill(
    slug: Annotated[str, typer.Argument(help="Ingested channel slug.")],
    model: Annotated[
        str | None, typer.Option("--model", help="LiteLLM model string (overrides config).")
    ] = None,
    display_name: Annotated[
        str | None, typer.Option("--display-name", help="Human-readable creator name.")
    ] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Estimate token count & USD cost without calling LLM.")
    ] = False,
    force: Annotated[
        bool, typer.Option("--force", help="Ignore cached per-video extractions.")
    ] = False,
    workspace: Annotated[
        Path | None, typer.Option("--workspace", "-w", help="Local workspace path.")
    ] = None,
) -> None:
    """Distill 4-layer mental models, checklist, and dated claims from ingested videos."""
    settings, store, ws, registry = _load_runtime(workspace=workspace, model=model)
    llm = LiteLLMClient(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        max_retries=settings.llm_max_retries,
    )
    pipeline = DistillPipeline(store=store, workspace=ws, llm=llm, market_registry=registry)

    if dry_run:
        est = pipeline.estimate_cost(slug, force=force)
        console.print(
            Panel(
                f"Model: [cyan]{est.model}[/cyan]\n"
                f"Pending LLM Calls: {est.call_count}\n"
                f"Estimated Input Tokens: {est.estimated_input_tokens:,}\n"
                f"Estimated Output Tokens: {est.estimated_output_tokens:,}\n"
                f"Approximate Cost: [bold yellow]~${est.estimated_cost_usd:.4f} USD[/bold yellow]",
                title="Dry-Run Cost Guardrail",
                border_style="yellow",
            )
        )
        return

    with console.status(f"[bold cyan]Distilling '{slug}' using {settings.llm_model}..."):
        persona, _, summary = pipeline.run(slug, display_name=display_name, force=force)

    cdir = ws.channel_dir(slug)
    console.print(
        Panel(
            f"Persona: [bold]{persona.display_name}[/bold] ({persona.investment_style})\n"
            f"Videos: {summary.videos_processed} (cached: {summary.videos_from_cache})\n"
            f"Heuristics: {summary.heuristics_count} | Checklist Items: {summary.checklist_count} | "
            f"Dated Claims: {summary.claims_count}\n"
            f"Playbook: [green]{cdir / 'playbook.md'}[/green]\n"
            f"Checklist: [green]{cdir / 'checklist.yaml'}[/green]\n"
            f"Claims: [green]{cdir / 'claims.jsonl'}[/green]",
            title="Distillation Complete",
            border_style="green",
        )
    )


@app.command()
def verify(
    slug: Annotated[str, typer.Argument(help="Distilled channel slug.")],
    horizon: Annotated[
        int, typer.Option("--horizon", help="Default evaluation horizon in calendar days.")
    ] = 90,
    hit_mode: Annotated[
        str,
        typer.Option("--hit-mode", help="Hit criterion: 'alpha' (beat benchmark) or 'direction'."),
    ] = "alpha",
    entry_lag: Annotated[
        int,
        typer.Option(
            "--entry-lag", min=0, help="Days after publish date for entry close (default: T+1)."
        ),
    ] = 1,
    min_sample: Annotated[
        int,
        typer.Option(
            "--min-sample",
            min=1,
            help="Minimum verified calls before claiming strengths/blind spots.",
        ),
    ] = 5,
    fixed_horizon: Annotated[
        bool,
        typer.Option(
            "--fixed-horizon",
            help="Score all claims at --horizon instead of matching each claim's timeframe.",
        ),
    ] = False,
    report: Annotated[
        bool, typer.Option("--report/--no-report", help="Generate standalone HTML scorecard.")
    ] = True,
    open_report: Annotated[
        bool, typer.Option("--open", help="Open HTML report in browser.")
    ] = False,
    workspace: Annotated[
        Path | None, typer.Option("--workspace", "-w", help="Local workspace path.")
    ] = None,
) -> None:
    """Backtest historical DatedClaims against real market prices and build a calibration scorecard."""
    if hit_mode not in {"alpha", "direction"}:
        raise typer.BadParameter("--hit-mode must be 'alpha' or 'direction'.")
    settings, _, ws, registry = _load_runtime(workspace=workspace)
    persona = ws.load_persona(slug)
    claims = ws.load_claims(slug)

    verifier = BacktestVerifier(
        market_registry=registry,
        horizons_days=settings.horizons_days,
        primary_horizon_days=horizon,
        use_claim_horizon=not fixed_horizon,
        entry_lag_days=entry_lag,
        hit_mode="direction" if hit_mode == "direction" else "alpha",
        min_sample_size=min_sample,
    )
    with console.status(f"[bold cyan]Backtesting {len(claims)} claim(s) for '{slug}'..."):
        scorecard = verifier.verify_channel(slug, persona.display_name, claims)
        sc_path = ws.save_scorecard(scorecard)
        rpath: Path | None = None
        if report:
            rpath = ws.report_path(slug)
            render_scorecard_html(persona, scorecard, claims, output_path=rpath)

    primary = scorecard.overall_primary
    hit_str = f"{primary.hit_rate_pct:.1f}%" if primary.hit_rate_pct is not None else "N/A"
    alpha_str = f"{primary.avg_alpha_pct:+.2f}%" if primary.avg_alpha_pct is not None else "N/A"

    body = (
        f"Verified Calls: {scorecard.verified_claims} / {scorecard.directional_claims} directional "
        f"(Conditional: {scorecard.conditional_claims}, Pending: {scorecard.pending_claims}, "
        f"Unverifiable: {scorecard.unverifiable_claims})\n"
        f"Mode: {scorecard.hit_mode} | Entry: T+{scorecard.entry_lag_days}d | "
        f"Hit Rate: [bold]{hit_str}[/bold] | Avg Alpha: [bold]{alpha_str}[/bold]\n"
        f"Calibration: {scorecard.calibration_guidance}\n"
        f"Scorecard JSON: [green]{sc_path}[/green]"
    )
    if rpath is not None:
        body += f"\nHTML Report: [green]{rpath}[/green]"

    console.print(
        Panel(body, title=f"Backtest Verification — {persona.display_name}", border_style="green")
    )

    if open_report and rpath is not None:
        webbrowser.open(rpath.resolve().as_uri())


@app.command("audit-citations")
def audit_citations_cmd(
    slug: Annotated[str, typer.Argument(help="Distilled channel slug.")],
    extractor: Annotated[
        str, typer.Option("--extractor", help="Extractor/model tag stored in SQLite.")
    ] = "mcp/claude",
    workspace: Annotated[
        Path | None, typer.Option("--workspace", "-w", help="Local workspace path.")
    ] = None,
) -> None:
    """Verify all stored extraction quotes & timestamps against actual video transcripts."""
    from backcast.mcp.service import BackCastMCPService

    svc = BackCastMCPService(workspace=workspace)
    res = svc.audit_citations(slug, extractor_tag=extractor)
    console.print(
        Panel(
            f"Channel: [cyan]{res['channel_slug']}[/cyan] | Videos Checked: {res['videos_checked']}\n"
            f"Verified Citations: [green]{res['verified_count']}[/green] / {res['total_citations']} "
            f"({res['grounding_rate_pct']:.1f}%) | Unverified: [red]{res['unverified_count']}[/red]",
            title="Citation Grounding Audit",
            border_style="green" if res["unverified_count"] == 0 else "yellow",
        )
    )
    for issue in res["issues"][:20]:
        console.print(
            f"  [red]- [{issue['item_type']}:{issue['item_id']}][/red] "
            f"{issue['video_id']}@{int(issue['claimed_timestamp_sec'])}s: {issue['issue']} "
            f'("{issue["quote"][:70]}")'
        )


@app.command()
def advise(
    ticker: Annotated[str, typer.Argument(help="Target ticker symbol (e.g. NVDA, MSFT, SPY).")],
    personas: Annotated[
        str, typer.Option("--personas", "-p", help="Comma-separated distilled channel slugs.")
    ],
    market: Annotated[
        str, typer.Option("--market", "-m", help="Market code (default: US).")
    ] = "US",
    redteam: Annotated[
        bool,
        typer.Option("--redteam/--no-redteam", help="Include Devil's Advocate red-team critique."),
    ] = True,
    model: Annotated[str | None, typer.Option("--model", help="LiteLLM model string.")] = None,
    out: Annotated[
        Path | None, typer.Option("--out", "-o", help="Optional path to save Markdown memo.")
    ] = None,
    workspace: Annotated[
        Path | None, typer.Option("--workspace", "-w", help="Local workspace path.")
    ] = None,
) -> None:
    """Evaluate a ticker using live data, calibrated persona checklists, and optional Red-Team critique."""
    settings, _, ws, registry = _load_runtime(workspace=workspace, model=model)
    slug_list = [s.strip() for s in personas.split(",") if s.strip()]
    llm = LiteLLMClient(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        max_retries=settings.llm_max_retries,
    )
    engine = InvestmentCommitteeEngine(workspace=ws, market_registry=registry, llm=llm)

    with console.status(f"[bold cyan]Convening Investment Committee on {ticker.upper()}..."):
        report = engine.advise(ticker, persona_slugs=slug_list, market=market, red_team=redteam)

    md = render_committee_markdown(report)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md, encoding="utf-8")
        console.print(f"[green]Saved committee memo to {out}[/green]")
    else:
        console.print(md)


@app.command()
def mcp(
    transport: Annotated[
        str,
        typer.Option("--transport", help="MCP transport: stdio (default) or streamable-http."),
    ] = "stdio",
    workspace: Annotated[
        Path | None, typer.Option("--workspace", "-w", help="Local workspace path.")
    ] = None,
) -> None:
    """Start the BackCast MCP server for Claude Code, Claude Desktop, or other MCP hosts."""
    from backcast.mcp.server import create_mcp_server

    server = create_mcp_server(workspace=workspace)
    if transport == "stdio":
        server.run(transport="stdio")
    elif transport == "streamable-http":
        server.run(transport="streamable-http")
    elif transport == "sse":
        server.run(transport="sse")
    else:
        raise typer.BadParameter("transport must be one of: stdio, streamable-http, sse")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
