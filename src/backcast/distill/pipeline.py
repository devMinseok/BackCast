"""Two-stage LLM knowledge distillation pipeline with checkpointing and dry-run cost preview."""

from __future__ import annotations

from dataclasses import dataclass

from backcast.distill.grounding import verify_extraction_citations
from backcast.distill.prompts import (
    CONSOLIDATION_SYSTEM_PROMPT,
    PER_VIDEO_SYSTEM_PROMPT,
    build_consolidation_user_prompt,
    build_per_video_user_prompt,
)
from backcast.llm.base import CostEstimate, LLMClient, LLMUsage, estimate_pipeline_cost
from backcast.market.registry import MarketProviderRegistry, infer_market_for_ticker
from backcast.models import DatedClaim, PersonaProfile, VideoExtractionResult, VideoRecord
from backcast.storage.checkpoint import CheckpointStore
from backcast.storage.workspace import WorkspaceManager


@dataclass(frozen=True)
class DistillSummary:
    """Summary of a completed distillation run."""

    channel_slug: str
    videos_processed: int
    videos_from_cache: int
    heuristics_count: int
    checklist_count: int
    claims_count: int
    usage: LLMUsage
    verified_citations: int = 0
    unverified_citations: int = 0


class DistillPipeline:
    """Extracts 4-layer persona artifacts & dated claims from ingested videos."""

    def __init__(
        self,
        store: CheckpointStore,
        workspace: WorkspaceManager,
        llm: LLMClient,
        market_registry: MarketProviderRegistry | None = None,
    ) -> None:
        self.store = store
        self.workspace = workspace
        self.llm = llm
        self.market_registry = market_registry

    def estimate_cost(self, channel_slug: str, *, force: bool = False) -> CostEstimate:
        """Compute dry-run token & USD cost estimate for uncached videos + consolidation."""
        videos = self.store.list_videos(channel_slug)
        pending_prompts: list[str] = []
        for video in videos:
            if not force and self.store.get_extraction(
                channel_slug, video.video_id, self.llm.model
            ):
                continue
            pending_prompts.append(PER_VIDEO_SYSTEM_PROMPT + build_per_video_user_prompt(video))
        # Account for Stage 2 consolidation call.
        if videos:
            pending_prompts.append(
                CONSOLIDATION_SYSTEM_PROMPT + ("x" * min(len(videos) * 1800, 30000))
            )
        return estimate_pipeline_cost(self.llm.model, pending_prompts)

    def run(
        self,
        channel_slug: str,
        *,
        display_name: str | None = None,
        force: bool = False,
    ) -> tuple[PersonaProfile, list[DatedClaim], DistillSummary]:
        """Run Stage-1 per-video extraction (resumable) and Stage-2 playbook consolidation."""
        videos = self.store.list_videos(channel_slug)
        if not videos:
            raise ValueError(
                f"No ingested videos found for '{channel_slug}'. Run `backcast ingest` first."
            )

        resolved_name = (
            display_name
            or next((v.channel_title for v in videos if v.channel_title), None)
            or channel_slug.replace("_", " ").title()
        )

        extractions: list[VideoExtractionResult] = []
        all_claims: list[DatedClaim] = []
        from_cache = 0
        verified_cites = 0
        unverified_cites = 0

        for video in videos:
            cached = (
                None
                if force
                else self.store.get_extraction(channel_slug, video.video_id, self.llm.model)
            )
            if cached is not None:
                extraction = cached
                from_cache += 1
            else:
                extraction = self._extract_video(video)
                self.store.save_extraction(channel_slug, video.video_id, self.llm.model, extraction)

            g_report = verify_extraction_citations(extraction, video)
            verified_cites += g_report.verified_count
            unverified_cites += g_report.unverified_count

            extractions.append(extraction)
            for claim in extraction.claims:
                normalized = self._normalize_claim(claim, video)
                all_claims.append(normalized)

        # Stage 2: Consolidate cross-video mental models into one PersonaProfile.
        persona = self.llm.generate_structured(
            system_prompt=CONSOLIDATION_SYSTEM_PROMPT,
            user_prompt=build_consolidation_user_prompt(channel_slug, resolved_name, extractions),
            response_model=PersonaProfile,
        )
        persona.channel_slug = channel_slug
        persona.display_name = resolved_name
        persona.source_video_count = len(videos)

        all_claims.sort(key=lambda c: (c.published_at, c.id))
        self.workspace.save_persona(persona)
        self.workspace.save_claims(channel_slug, all_claims)

        summary = DistillSummary(
            channel_slug=channel_slug,
            videos_processed=len(videos),
            videos_from_cache=from_cache,
            heuristics_count=len(persona.heuristics),
            checklist_count=len(persona.checklist),
            claims_count=len(all_claims),
            usage=self.llm.usage_summary(),
            verified_citations=verified_cites,
            unverified_citations=unverified_cites,
        )
        return persona, all_claims, summary

    def _extract_video(self, video: VideoRecord) -> VideoExtractionResult:
        return self.llm.generate_structured(
            system_prompt=PER_VIDEO_SYSTEM_PROMPT,
            user_prompt=build_per_video_user_prompt(video),
            response_model=VideoExtractionResult,
        )

    def _normalize_claim(self, claim: DatedClaim, video: VideoRecord) -> DatedClaim:
        """Ensure temporal metadata, regime tag, market code, and canonical ticker symbol are consistent."""
        inferred_market = infer_market_for_ticker(claim.ticker, claim.market)
        updated = claim.model_copy(
            update={
                "channel_slug": video.channel_slug,
                "video_id": video.video_id,
                "video_title": claim.video_title or video.title,
                "published_at": video.published_at,
                "market": inferred_market,
                "regime_at_claim": (
                    video.market_regime.regime_label
                    if video.market_regime is not None
                    else claim.regime_at_claim
                ),
            }
        )
        if updated.ticker and self.market_registry is not None:
            try:
                provider = self.market_registry.get_for_market(updated.market)
                norm = provider.normalize_ticker(updated.ticker, market=updated.market)
                if norm:
                    updated.ticker = norm
            except KeyError:
                pass
        return updated
