"""Core service methods backing the BackCast MCP server (testable without MCP transport)."""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path
from typing import Any

from backcast.advise.committee import _select_relevant_past_claims
from backcast.config import BackCastSettings
from backcast.distill.grounding import verify_extraction_citations
from backcast.ingest.triage import DEFAULT_TRIAGE_TOPIC
from backcast.ingest.youtube import YouTubeIngestor, slugify_channel
from backcast.market.registry import MarketProviderRegistry, infer_market_for_ticker
from backcast.models import (
    ChecklistItem,
    Citation,
    DatedClaim,
    Heuristic,
    HitMode,
    PersonaProfile,
    TriageDecision,
    VideoCandidate,
    VideoExtractionResult,
)
from backcast.report.html import render_scorecard_html
from backcast.storage.checkpoint import CheckpointStore
from backcast.storage.workspace import WorkspaceManager
from backcast.verify.backtester import BacktestVerifier

DEFAULT_MCP_EXTRACTOR = "mcp/claude"

_VALID_CATEGORIES = {
    "macro",
    "industry",
    "moat",
    "financials",
    "valuation",
    "catalysts",
    "risk",
    "technicals",
}
_VALID_STANCES = {"bullish", "bearish", "neutral", "avoid", "conditional"}
_VALID_DIRECTIONAL = {"bullish", "bearish", "avoid"}
_VALID_CONDITION_STATUS = {"untriggered", "triggered", "invalidated", "unknown"}
_VALID_CONVICTIONS = {"low", "medium", "high"}
_VALID_HORIZONS = {"short_term", "medium_term", "long_term", "unspecified"}
_VALID_VIDEO_CATEGORIES = {
    "stock_analysis",
    "macro_outlook",
    "investing_philosophy",
    "portfolio_strategy",
    "earnings_review",
    "news_recap",
    "vlog_promo",
    "shorts_clip",
    "irrelevant",
}
_VIDEO_CATEGORY_ALIASES = {
    "macro": "macro_outlook",
    "economy": "macro_outlook",
    "stock": "stock_analysis",
    "stocks": "stock_analysis",
    "equity": "stock_analysis",
    "philosophy": "investing_philosophy",
    "strategy": "portfolio_strategy",
    "portfolio": "portfolio_strategy",
    "earnings": "earnings_review",
    "news": "news_recap",
    "promo": "vlog_promo",
    "vlog": "vlog_promo",
    "shorts": "shorts_clip",
}


def _safe_video_category(val: Any, *, keep: bool) -> Any:
    s = str(val or "").strip().lower().replace("-", "_").replace(" ", "_")
    if s in _VALID_VIDEO_CATEGORIES:
        return s
    if s in _VIDEO_CATEGORY_ALIASES:
        return _VIDEO_CATEGORY_ALIASES[s]
    return "stock_analysis" if keep else "irrelevant"


def _safe_category(val: Any) -> Any:
    s = str(val or "financials").strip().lower()
    return s if s in _VALID_CATEGORIES else "financials"


def _build_citations(
    item: dict[str, Any],
    default_video_id: str,
) -> list[Citation]:
    raw_cites = item.get("citations")
    if isinstance(raw_cites, list) and raw_cites:
        built: list[Citation] = []
        for c in raw_cites:
            if isinstance(c, dict):
                built.append(
                    Citation(
                        video_id=str(c.get("video_id") or default_video_id),
                        timestamp_sec=max(0.0, float(c.get("timestamp_sec", 0.0))),
                        quote=str(c.get("quote") or "Referenced in video transcript.").strip()
                        or "Referenced in video transcript.",
                    )
                )
        if built:
            return built

    quote = str(item.get("quote") or item.get("rule") or item.get("criterion") or "").strip()
    return [
        Citation(
            video_id=str(item.get("video_id") or default_video_id),
            timestamp_sec=max(0.0, float(item.get("timestamp_sec", 0.0))),
            quote=quote or "Referenced in video transcript.",
        )
    ]


class BackCastMCPService:
    """Stateless-friendly facade exposing BackCast pipelines to MCP hosts like Claude Code."""

    def __init__(
        self,
        workspace: Path | None = None,
        market_registry: MarketProviderRegistry | None = None,
    ) -> None:
        self.settings = BackCastSettings.load(workspace=workspace)
        self.store = CheckpointStore(self.settings.db_path)
        self.workspace = WorkspaceManager(self.settings.workspace)
        self.market_registry = market_registry or MarketProviderRegistry.create_default(
            cache=self.store
        )
        self._last_scan: dict[str, dict[str, VideoCandidate]] = {}

    def scan_channel(
        self,
        url: str,
        slug: str,
        *,
        scan_limit: int = 100,
        min_duration_sec: int = 90,
        since: str | None = None,
    ) -> dict[str, Any]:
        """Scan channel/playlist metadata without downloading transcripts."""
        norm_slug = slugify_channel(slug)
        ingestor = YouTubeIngestor(store=self.store, market_registry=self.market_registry)
        all_candidates = ingestor.scan_candidates(url, scan_limit=scan_limit)
        since_date = date.fromisoformat(since) if since else None

        eligible: list[dict[str, Any]] = []
        filtered_out = 0
        self._last_scan[norm_slug] = {}

        for c in all_candidates:
            self._last_scan[norm_slug][c.video_id] = c
            if c.duration_sec > 0 and c.duration_sec < min_duration_sec:
                filtered_out += 1
                continue
            if (
                since_date is not None
                and c.published_at is not None
                and c.published_at < since_date
            ):
                filtered_out += 1
                continue
            eligible.append(
                {
                    "video_id": c.video_id,
                    "title": c.title,
                    "published_at": c.published_at.isoformat() if c.published_at else None,
                    "duration_sec": c.duration_sec,
                    "view_count": c.view_count,
                    "already_ingested": self.store.has_video(norm_slug, c.video_id),
                    "description_snippet": c.description_snippet[:160],
                }
            )

        return {
            "channel_slug": norm_slug,
            "total_scanned": len(all_candidates),
            "hard_filtered_out": filtered_out,
            "eligible_count": len(eligible),
            "candidates": eligible,
        }

    def save_triage_decisions(
        self,
        slug: str,
        decisions: list[dict[str, Any]],
        *,
        topic: str = DEFAULT_TRIAGE_TOPIC,
        extractor_tag: str = DEFAULT_MCP_EXTRACTOR,
    ) -> dict[str, Any]:
        """Persist host-AI triage decisions to SQLite cache and editable triage.yaml."""
        norm_slug = slugify_channel(slug)
        from backcast.ingest.triage import _topic_key

        parsed: list[TriageDecision] = []
        candidates: list[VideoCandidate] = []
        scan_map = self._last_scan.get(norm_slug, {})

        for row in decisions:
            vid = str(row["video_id"]).strip()
            keep = str(row.get("decision", "skip")).strip().lower() == "keep"
            td = TriageDecision(
                video_id=vid,
                decision="keep" if keep else "skip",
                category=_safe_video_category(row.get("category"), keep=keep),
                relevance_score=max(0.0, min(1.0, float(row.get("relevance_score", 0.7)))),
                reason=str(row.get("reason") or "Selected by MCP host AI."),
            )
            parsed.append(td)
            cand = scan_map.get(vid) or VideoCandidate(
                video_id=vid,
                title=str(row.get("title") or vid),
                url=f"https://www.youtube.com/watch?v={vid}",
            )
            candidates.append(cand)

        self.store.save_triage_decisions(norm_slug, _topic_key(topic), extractor_tag, parsed)
        triage_path = self.workspace.save_triage(norm_slug, candidates, parsed)
        kept_ids = [d.video_id for d in parsed if d.decision == "keep"]
        return {
            "channel_slug": norm_slug,
            "saved_count": len(parsed),
            "kept_count": len(kept_ids),
            "kept_video_ids": kept_ids,
            "triage_file": str(triage_path),
        }

    def ingest_selected_videos(
        self,
        slug: str,
        video_ids: list[str],
        *,
        languages: str = "ko,en",
        market: str = "US",
        attach_regime: bool = True,
        force: bool = False,
    ) -> dict[str, Any]:
        """Download timestamped transcripts and publish-date market regimes for selected videos."""
        norm_slug = slugify_channel(slug)
        scan_map = self._last_scan.get(norm_slug, {})
        candidates: list[VideoCandidate] = []
        for vid in video_ids:
            cleaned = vid.strip()
            if not cleaned:
                continue
            candidates.append(
                scan_map.get(cleaned)
                or VideoCandidate(
                    video_id=cleaned,
                    title=cleaned,
                    url=f"https://www.youtube.com/watch?v={cleaned}",
                )
            )

        ingestor = YouTubeIngestor(
            store=self.store,
            market_registry=self.market_registry,
            default_market=market,
        )
        lang_list = [x.strip() for x in languages.split(",") if x.strip()]
        summary = ingestor.ingest_candidates(
            candidates,
            channel_slug=norm_slug,
            languages=lang_list,
            attach_regime=attach_regime,
            force=force,
        )
        return {
            "channel_slug": summary.channel_slug,
            "requested": summary.discovered,
            "ingested": summary.ingested,
            "skipped_cached": summary.skipped_cached,
            "skipped_no_transcript": summary.skipped_no_transcript,
            "error_samples": list(summary.error_samples),
            "skipped_no_date": summary.skipped_no_date,
            "stopped_reason": summary.stopped_reason,
            "next_available_at": (
                summary.next_available_at.isoformat() if summary.next_available_at else None
            ),
        }

    def get_ingest_queue_status(self, slug: str) -> dict[str, Any]:
        """Inspect triaged ingestion queue progress, 24h cap usage, and next resume time."""
        norm_slug = slugify_channel(slug)
        kept = self.workspace.load_triage_kept_candidates(norm_slug)
        ingestor = YouTubeIngestor(store=self.store, market_registry=self.market_registry)
        st = ingestor.queue_status(norm_slug, kept)
        return {
            "channel_slug": st.channel_slug,
            "total_triaged_keep": st.total_candidates,
            "already_ingested": st.already_ingested,
            "remaining_count": len(st.remaining_video_ids),
            "remaining_video_ids": list(st.remaining_video_ids),
            "fetches_last_24h": st.fetches_last_24h,
            "daily_limit": st.daily_limit,
            "blocked_in_last_24h": st.blocked_in_last_24h,
            "wait_seconds": st.wait_seconds,
            "next_available_at": (
                st.next_available_at.isoformat() if st.next_available_at else None
            ),
            "estimated_days_remaining": st.estimated_days_remaining,
        }

    def list_channel_videos(
        self,
        slug: str,
        *,
        only_unextracted: bool = False,
        extractor_tag: str = DEFAULT_MCP_EXTRACTOR,
    ) -> dict[str, Any]:
        """List ingested videos and their distillation checkpoint status."""
        norm_slug = slugify_channel(slug)
        videos = self.store.list_videos(norm_slug)
        items: list[dict[str, Any]] = []
        for v in videos:
            extracted = self.store.get_extraction(norm_slug, v.video_id, extractor_tag) is not None
            if only_unextracted and extracted:
                continue
            items.append(
                {
                    "video_id": v.video_id,
                    "title": v.title,
                    "published_at": v.published_at.isoformat(),
                    "duration_sec": v.duration_sec,
                    "language": v.language,
                    "market_regime": v.market_regime.summary_line() if v.market_regime else None,
                    "extracted": extracted,
                    "url": v.url,
                }
            )
        return {
            "channel_slug": norm_slug,
            "total_ingested": len(videos),
            "returned": len(items),
            "videos": items,
        }

    def get_video_transcript(
        self,
        slug: str,
        video_id: str,
        *,
        max_chars: int = 28_000,
    ) -> dict[str, Any]:
        """Return timestamped [MM:SS] transcript and publish-date market regime for distillation."""
        norm_slug = slugify_channel(slug)
        videos = self.store.list_videos(norm_slug)
        video = next((v for v in videos if v.video_id == video_id), None)
        if video is None:
            raise KeyError(
                f"Video '{video_id}' not found in channel '{norm_slug}'. "
                "Call `ingest_selected_videos` first."
            )
        return {
            "channel_slug": norm_slug,
            "video_id": video.video_id,
            "title": video.title,
            "channel_title": video.channel_title,
            "published_at": video.published_at.isoformat(),
            "url": video.url,
            "language": video.language,
            "market_regime": (
                video.market_regime.model_dump(mode="json") if video.market_regime else None
            ),
            "transcript": video.formatted_transcript(max_chars=max_chars),
        }

    def save_video_extraction(
        self,
        slug: str,
        video_id: str,
        *,
        heuristics: list[dict[str, Any]] | None = None,
        checklist_items: list[dict[str, Any]] | None = None,
        claims: list[dict[str, Any]] | None = None,
        style_observations: list[str] | None = None,
        detected_biases: list[str] | None = None,
        extractor_tag: str = DEFAULT_MCP_EXTRACTOR,
        strict_citations: bool = False,
    ) -> dict[str, Any]:
        """Validate, citation-audit, and checkpoint 4-layer extractions for one ingested video."""
        norm_slug = slugify_channel(slug)
        videos = self.store.list_videos(norm_slug)
        video = next((v for v in videos if v.video_id == video_id), None)
        if video is None:
            raise KeyError(f"Video '{video_id}' not found in channel '{norm_slug}'.")

        parsed_heuristics: list[Heuristic] = []
        for idx, h in enumerate(heuristics or [], start=1):
            parsed_heuristics.append(
                Heuristic(
                    id=str(h.get("id") or f"h_{video_id}_{idx}"),
                    rule=str(h["rule"]),
                    condition=str(h.get("condition") or "General investing decision"),
                    action=str(h.get("action") or h["rule"]),
                    rationale=str(h.get("rationale") or "Distilled from creator commentary."),
                    category=_safe_category(h.get("category")),
                    citations=_build_citations(h, video_id),
                )
            )

        parsed_checklist: list[ChecklistItem] = []
        for idx, c in enumerate(checklist_items or [], start=1):
            parsed_checklist.append(
                ChecklistItem(
                    id=str(c.get("id") or f"ck_{video_id}_{idx}"),
                    category=_safe_category(c.get("category")),
                    criterion=str(c["criterion"]),
                    weight=max(0.1, min(5.0, float(c.get("weight", 1.5)))),
                    bullish_signal=str(c.get("bullish_signal") or "Passes creator standard"),
                    red_flag=str(c.get("red_flag") or "Fails creator standard"),
                    citations=_build_citations(c, video_id),
                )
            )

        parsed_claims: list[DatedClaim] = []
        regime_label = video.market_regime.regime_label if video.market_regime else "unknown"
        for idx, cl in enumerate(claims or [], start=1):
            raw_ticker = cl.get("ticker")
            ticker_str = str(raw_ticker).strip() if raw_ticker else None
            explicit_market = str(cl.get("market") or self.settings.default_market).upper()
            market = infer_market_for_ticker(ticker_str, explicit_market)
            if ticker_str:
                try:
                    provider = self.market_registry.get_for_market(market)
                    norm_tk = provider.normalize_ticker(ticker_str, market=market)
                    if norm_tk:
                        ticker_str = norm_tk
                except KeyError:
                    pass

            stance_raw = str(cl.get("stance", "neutral")).strip().lower()
            stance = stance_raw if stance_raw in _VALID_STANCES else "neutral"
            conv_raw = str(cl.get("conviction", "medium")).strip().lower()
            conviction = conv_raw if conv_raw in _VALID_CONVICTIONS else "medium"
            hor_raw = str(cl.get("horizon", "medium_term")).strip().lower()
            horizon = hor_raw if hor_raw in _VALID_HORIZONS else "medium_term"

            exp_raw = cl.get("expected_direction")
            exp_dir = (
                str(exp_raw).strip().lower()
                if exp_raw and str(exp_raw).strip().lower() in _VALID_DIRECTIONAL
                else None
            )
            default_cond = "untriggered" if stance == "conditional" else "unknown"
            cond_st_raw = str(cl.get("condition_status", default_cond)).strip().lower()
            cond_status = cond_st_raw if cond_st_raw in _VALID_CONDITION_STATUS else "unknown"
            trig_raw = cl.get("triggered_at")
            trig_date = date.fromisoformat(str(trig_raw)) if trig_raw else None

            cite_list = _build_citations(cl, video_id)
            parsed_claims.append(
                DatedClaim(
                    id=str(cl.get("id") or f"cl_{video_id}_{idx}"),
                    channel_slug=norm_slug,
                    video_id=video_id,
                    video_title=video.title,
                    published_at=video.published_at,
                    raw_mention=str(cl.get("raw_mention") or ticker_str or "Market"),
                    ticker=ticker_str,
                    market=market,
                    stance=stance,  # type: ignore[arg-type]
                    conviction=conviction,  # type: ignore[arg-type]
                    horizon=horizon,  # type: ignore[arg-type]
                    thesis=str(cl["thesis"]),
                    trigger_condition=(
                        str(cl["trigger_condition"]) if cl.get("trigger_condition") else None
                    ),
                    expected_direction=exp_dir,  # type: ignore[arg-type]
                    condition_status=cond_status,  # type: ignore[arg-type]
                    triggered_at=trig_date,
                    catalysts=[str(x) for x in cl.get("catalysts", [])],
                    invalidation_conditions=[str(x) for x in cl.get("invalidation_conditions", [])],
                    regime_at_claim=regime_label,
                    citation=cite_list[0],
                )
            )

        result = VideoExtractionResult(
            heuristics=parsed_heuristics,
            checklist_items=parsed_checklist,
            claims=parsed_claims,
            style_observations=[str(x) for x in (style_observations or [])],
            detected_biases=[str(x) for x in (detected_biases or [])],
        )

        grounding = verify_extraction_citations(result, video)
        if strict_citations and grounding.unverified_count > 0:
            raise ValueError(
                f"Rejected extraction for {video_id}: {grounding.unverified_count} unverified citation(s). "
                f"First issue: {grounding.issues[0].issue} (quote='{grounding.issues[0].quote[:60]}')"
            )

        self.store.save_extraction(norm_slug, video_id, extractor_tag, result)
        return {
            "channel_slug": norm_slug,
            "video_id": video_id,
            "saved_heuristics": len(parsed_heuristics),
            "saved_checklist_items": len(parsed_checklist),
            "saved_claims": len(parsed_claims),
            "citation_verification": grounding.model_dump(mode="json"),
        }

    def audit_citations(
        self,
        slug: str,
        *,
        extractor_tag: str = DEFAULT_MCP_EXTRACTOR,
    ) -> dict[str, Any]:
        """Audit all saved extractions for a channel against actual stored video transcripts."""
        norm_slug = slugify_channel(slug)
        videos = self.store.list_videos(norm_slug)
        total = 0
        verified = 0
        all_issues: list[dict[str, Any]] = []
        videos_checked = 0

        for v in videos:
            ext = self.store.get_extraction(norm_slug, v.video_id, extractor_tag)
            if ext is None:
                continue
            videos_checked += 1
            rep = verify_extraction_citations(ext, v)
            total += rep.total_citations
            verified += rep.verified_count
            all_issues.extend(issue.model_dump(mode="json") for issue in rep.issues)

        rate = round((verified / total) * 100.0, 1) if total > 0 else 100.0
        return {
            "channel_slug": norm_slug,
            "videos_checked": videos_checked,
            "total_citations": total,
            "verified_count": verified,
            "unverified_count": len(all_issues),
            "grounding_rate_pct": rate,
            "issues": all_issues,
        }

    def update_claim_condition(
        self,
        slug: str,
        claim_id: str,
        *,
        condition_status: str,
        triggered_at: str | None = None,
    ) -> dict[str, Any]:
        """Mark a conditional macro claim as triggered/invalidated/untriggered in claims.jsonl."""
        norm_slug = slugify_channel(slug)
        status_clean = condition_status.strip().lower()
        if status_clean not in _VALID_CONDITION_STATUS:
            raise ValueError(f"condition_status must be one of {sorted(_VALID_CONDITION_STATUS)}")
        trig_date = date.fromisoformat(triggered_at) if triggered_at else None
        if status_clean == "triggered" and trig_date is None:
            trig_date = date.today()

        claims = self.workspace.load_claims(norm_slug)
        updated_claim: DatedClaim | None = None
        new_claims: list[DatedClaim] = []
        for c in claims:
            if c.id == claim_id:
                updated_claim = c.model_copy(
                    update={"condition_status": status_clean, "triggered_at": trig_date}
                )
                new_claims.append(updated_claim)
            else:
                new_claims.append(c)

        if updated_claim is None:
            raise KeyError(f"Claim '{claim_id}' not found in channel '{norm_slug}'.")
        self.workspace.save_claims(norm_slug, new_claims)
        return {
            "channel_slug": norm_slug,
            "claim_id": updated_claim.id,
            "ticker": updated_claim.ticker,
            "condition_status": updated_claim.condition_status,
            "triggered_at": (
                updated_claim.triggered_at.isoformat() if updated_claim.triggered_at else None
            ),
        }

    def save_persona_playbook(
        self,
        slug: str,
        *,
        display_name: str,
        investment_style: str,
        core_philosophy: str,
        tone_notes: str = "",
        known_biases: list[str] | None = None,
        heuristics: list[dict[str, Any]] | None = None,
        checklist: list[dict[str, Any]] | None = None,
        extractor_tag: str = DEFAULT_MCP_EXTRACTOR,
    ) -> dict[str, Any]:
        """Consolidate extracted claims and persist editable persona.yaml, checklist.yaml, playbook.md."""
        norm_slug = slugify_channel(slug)
        videos = self.store.list_videos(norm_slug)
        extracted_list: list[VideoExtractionResult] = []
        all_claims: list[DatedClaim] = []
        seen_claim_ids: set[str] = set()

        for v in videos:
            ext = self.store.get_extraction(norm_slug, v.video_id, extractor_tag)
            if ext is None:
                continue
            extracted_list.append(ext)
            for cl in ext.claims:
                if cl.id not in seen_claim_ids:
                    seen_claim_ids.add(cl.id)
                    all_claims.append(cl)

        final_heuristics: list[Heuristic] = []
        if heuristics is not None:
            for idx, h in enumerate(heuristics, start=1):
                final_heuristics.append(
                    Heuristic(
                        id=str(h.get("id") or f"H{idx}"),
                        rule=str(h["rule"]),
                        condition=str(h.get("condition") or "General investing decision"),
                        action=str(h.get("action") or h["rule"]),
                        rationale=str(h.get("rationale") or "Distilled across channel videos."),
                        category=_safe_category(h.get("category")),
                        citations=_build_citations(h, videos[0].video_id if videos else norm_slug),
                    )
                )
        else:
            for ext in extracted_list:
                final_heuristics.extend(ext.heuristics)

        final_checklist: list[ChecklistItem] = []
        if checklist is not None:
            for idx, item in enumerate(checklist, start=1):
                final_checklist.append(
                    ChecklistItem(
                        id=str(item.get("id") or f"CK{idx}"),
                        category=_safe_category(item.get("category")),
                        criterion=str(item["criterion"]),
                        weight=max(0.1, min(5.0, float(item.get("weight", 1.5)))),
                        bullish_signal=str(item.get("bullish_signal") or "Strong pass"),
                        red_flag=str(item.get("red_flag") or "Dealbreaker"),
                        citations=_build_citations(
                            item, videos[0].video_id if videos else norm_slug
                        ),
                    )
                )
        else:
            for ext in extracted_list:
                final_checklist.extend(ext.checklist_items)

        persona = PersonaProfile(
            channel_slug=norm_slug,
            display_name=display_name,
            investment_style=investment_style,
            core_philosophy=core_philosophy,
            tone_notes=tone_notes,
            known_biases=[str(x) for x in (known_biases or [])],
            heuristics=final_heuristics,
            checklist=final_checklist,
            source_video_count=len(extracted_list) or len(videos),
        )
        all_claims.sort(key=lambda c: (c.published_at, c.id))
        paths = self.workspace.save_persona(persona)
        claims_path = self.workspace.save_claims(norm_slug, all_claims)

        return {
            "channel_slug": norm_slug,
            "display_name": persona.display_name,
            "heuristics_count": len(final_heuristics),
            "checklist_count": len(final_checklist),
            "claims_count": len(all_claims),
            "artifacts": {
                "playbook": str(paths["playbook"]),
                "checklist": str(paths["checklist"]),
                "persona": str(paths["persona"]),
                "claims": str(claims_path),
            },
        }

    def verify_channel(
        self,
        slug: str,
        *,
        primary_horizon_days: int = 90,
        generate_html_report: bool = True,
        hit_mode: HitMode = "alpha",
        entry_lag_days: int = 1,
        min_sample_size: int = 5,
        use_claim_horizon: bool = True,
    ) -> dict[str, Any]:
        """Backtest all dated claims against real market prices and generate HTML scorecard."""
        norm_slug = slugify_channel(slug)
        persona = self.workspace.load_persona(norm_slug)
        claims = self.workspace.load_claims(norm_slug)
        verifier = BacktestVerifier(
            market_registry=self.market_registry,
            horizons_days=self.settings.horizons_days,
            primary_horizon_days=primary_horizon_days,
            use_claim_horizon=use_claim_horizon,
            entry_lag_days=entry_lag_days,
            hit_mode=hit_mode,
            min_sample_size=min_sample_size,
        )
        scorecard = verifier.verify_channel(norm_slug, persona.display_name, claims)
        sc_path = self.workspace.save_scorecard(scorecard)
        report_path: str | None = None
        if generate_html_report:
            rpath = self.workspace.report_path(norm_slug)
            render_scorecard_html(persona, scorecard, claims, output_path=rpath)
            report_path = str(rpath)

        primary = scorecard.overall_primary
        return {
            "channel_slug": norm_slug,
            "display_name": persona.display_name,
            "primary_horizon_days": scorecard.primary_horizon_days,
            "hit_mode": scorecard.hit_mode,
            "entry_lag_days": scorecard.entry_lag_days,
            "min_sample_size": scorecard.min_sample_size,
            "sample_sufficient": scorecard.sample_sufficient,
            "total_claims": scorecard.total_claims,
            "directional_claims": scorecard.directional_claims,
            "conditional_claims": scorecard.conditional_claims,
            "verified_claims": scorecard.verified_claims,
            "pending_claims": scorecard.pending_claims,
            "unverifiable_claims": scorecard.unverifiable_claims,
            "hit_rate_pct": primary.hit_rate_pct,
            "avg_return_pct": primary.avg_return_pct,
            "avg_alpha_pct": primary.avg_alpha_pct,
            "strengths": scorecard.strengths,
            "blind_spots": scorecard.blind_spots,
            "calibration_guidance": scorecard.calibration_guidance,
            "scorecard_path": str(sc_path),
            "report_html_path": report_path,
        }

    def list_personas(self) -> dict[str, Any]:
        """List all distilled personas and backtest status in the local workspace."""
        channels_root = self.workspace.root / "channels"
        results: list[dict[str, Any]] = []
        if channels_root.exists():
            for child in sorted(channels_root.iterdir()):
                if not child.is_dir() or not (child / "persona.yaml").exists():
                    continue
                slug = child.name
                persona = self.workspace.load_persona(slug)
                sc = self.workspace.load_scorecard(slug)
                primary = sc.by_horizon.get(sc.primary_horizon_days) if sc else None
                results.append(
                    {
                        "channel_slug": slug,
                        "display_name": persona.display_name,
                        "investment_style": persona.investment_style,
                        "source_video_count": persona.source_video_count,
                        "heuristics_count": len(persona.heuristics),
                        "checklist_count": len(persona.checklist),
                        "verified_claims": sc.verified_claims if sc else 0,
                        "hit_rate_pct": primary.hit_rate_pct if primary else None,
                        "avg_alpha_pct": primary.avg_alpha_pct if primary else None,
                        "report_html": (
                            str(self.workspace.report_path(slug))
                            if self.workspace.report_path(slug).exists()
                            else None
                        ),
                    }
                )
        return {"count": len(results), "personas": results}

    def get_advisory_context(
        self,
        ticker: str,
        persona_slugs: list[str],
        *,
        market: str = "US",
    ) -> dict[str, Any]:
        """Bundle live fundamentals, current market regime, playbooks, and empirical calibration."""
        provider = self.market_registry.get_for_market(market)
        norm_ticker = provider.normalize_ticker(ticker, market=market) or ticker.strip().upper()
        fundamentals = provider.get_fundamentals(norm_ticker)
        regime = provider.get_market_regime(date.today())
        regime_label = regime.regime_label if regime else "unknown"

        personas_payload: list[dict[str, Any]] = []
        for raw_slug in persona_slugs:
            slug = slugify_channel(raw_slug)
            persona = self.workspace.load_persona(slug)
            scorecard = self.workspace.load_scorecard(slug)
            claims = self.workspace.load_claims(slug)
            precedents = _select_relevant_past_claims(claims, norm_ticker, regime_label)
            personas_payload.append(
                {
                    "persona": persona.model_dump(mode="json"),
                    "calibration": (
                        {
                            "primary_horizon_days": scorecard.primary_horizon_days,
                            "verified_claims": scorecard.verified_claims,
                            "strengths": scorecard.strengths,
                            "blind_spots": scorecard.blind_spots,
                            "calibration_guidance": scorecard.calibration_guidance,
                        }
                        if scorecard
                        else None
                    ),
                    "relevant_past_claims": [c.model_dump(mode="json") for c in precedents],
                }
            )

        return {
            "ticker": norm_ticker,
            "market": market.upper(),
            "as_of": date.today().isoformat(),
            "live_fundamentals": fundamentals.model_dump(mode="json") if fundamentals else None,
            "current_market_regime": regime.model_dump(mode="json") if regime else None,
            "personas": personas_payload,
        }

    def save_committee_memo(
        self,
        ticker: str,
        markdown: str,
        *,
        filename: str | None = None,
    ) -> dict[str, Any]:
        """Save an Investment Committee markdown memo under workspace/memos/."""
        memos_dir = self.workspace.root / "memos"
        memos_dir.mkdir(parents=True, exist_ok=True)
        safe_ticker = re.sub(r"[^A-Za-z0-9._-]+", "_", ticker.strip().upper()) or "MEMO"
        name = filename or f"{date.today().isoformat()}_{safe_ticker}_ic_memo.md"
        safe_name = Path(name).name
        target = memos_dir / safe_name
        target.write_text(markdown, encoding="utf-8")
        return {"saved_path": str(target), "bytes": len(markdown.encode("utf-8"))}
