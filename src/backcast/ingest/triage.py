"""AI-powered pre-ingestion video triage (2-stage funnel: cheap metadata filter -> transcript ingest)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import date

from backcast.llm.base import CostEstimate, LLMClient, LLMUsage, estimate_pipeline_cost
from backcast.models import TriageBatchResult, TriageDecision, VideoCandidate
from backcast.storage.checkpoint import CheckpointStore

DEFAULT_TRIAGE_TOPIC = (
    "Substantive equity/ETF analysis, macro/market regime outlook, earnings deep dives, "
    "investing mental models, valuation frameworks, and portfolio risk management."
)

TRIAGE_SYSTEM_PROMPT = """You are an investment research curator filtering a YouTube channel's video catalog BEFORE downloading transcripts.

Your goal is to maximize signal-to-noise for building an investing persona and backtesting historical calls.

CLASSIFICATION RULES:
- KEEP (`decision: "keep"`):
  - `stock_analysis`: Deep dives or concrete theses on specific stocks/ETFs/sectors
  - `macro_outlook`: Interest rates, inflation, liquidity, market cycle, or regime analysis
  - `investing_philosophy`: Timeless rules, mental models, valuation/checklist frameworks
  - `portfolio_strategy`: Position sizing, risk management, asset allocation, hedging
  - `earnings_review`: Earnings breakdowns or guidance analysis with investment takeaways
- SKIP (`decision: "skip"`):
  - `vlog_promo`: Personal vlogs, channel updates, course/membership promos, giveaways, Q&A banter
  - `shorts_clip`: Clickbait reaction clips or ultra-short teasers without thesis depth
  - `news_recap`: Pure headline reading without analytical framework or actionable view (keep only if aligned with topic and clearly analytical)
  - `irrelevant`: Non-investing content (lifestyle, travel, politics unrelated to markets, etc.)

SCORING:
- Assign `relevance_score` from 0.0 (pure noise) to 1.0 (must-ingest high-signal investing analysis aligned with the requested focus topic).
- Return one decision for EVERY `video_id` in the input list with a concise 1-sentence `reason`.
"""


@dataclass(frozen=True)
class TriageSummary:
    """Summary of an AI video triage run."""

    channel_slug: str
    scanned: int
    hard_filtered: int
    evaluated_by_ai: int
    from_cache: int
    kept: int
    skipped: int
    usage: LLMUsage


def _topic_key(topic: str) -> str:
    norm = " ".join(topic.strip().lower().split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def _build_batch_prompt(topic: str, batch: list[VideoCandidate]) -> str:
    lines = [
        f"TARGET_INVESTING_FOCUS: {topic}",
        "",
        "CANDIDATE VIDEOS TO CLASSIFY:",
    ]
    for idx, c in enumerate(batch, start=1):
        mins = c.duration_sec // 60
        secs = c.duration_sec % 60
        pub = c.published_at.isoformat() if c.published_at else "unknown"
        views = f"{c.view_count:,}" if c.view_count is not None else "n/a"
        desc = f" | desc={c.description_snippet[:160]}" if c.description_snippet else ""
        lines.append(
            f"{idx}. video_id={c.video_id} | date={pub} | dur={mins}m{secs:02d}s | "
            f"views={views} | title={c.title}{desc}"
        )
    return "\n".join(lines)


class VideoTriageEngine:
    """Batched AI pre-filter that selects high-signal videos before expensive transcript ingestion."""

    def __init__(
        self,
        store: CheckpointStore,
        llm: LLMClient,
        *,
        batch_size: int = 40,
    ) -> None:
        self.store = store
        self.llm = llm
        self.batch_size = max(1, batch_size)

    def prefilter_candidates(
        self,
        candidates: list[VideoCandidate],
        *,
        min_duration_sec: int = 90,
        max_duration_sec: int | None = None,
        since: date | None = None,
    ) -> tuple[list[VideoCandidate], list[TriageDecision]]:
        """Apply fast deterministic hard filters (Shorts, date window) before calling the LLM."""
        eligible: list[VideoCandidate] = []
        hard_skips: list[TriageDecision] = []

        for c in candidates:
            if c.duration_sec > 0 and c.duration_sec < min_duration_sec:
                hard_skips.append(
                    TriageDecision(
                        video_id=c.video_id,
                        decision="skip",
                        category="shorts_clip",
                        relevance_score=0.05,
                        reason=f"Filtered out as short clip ({c.duration_sec}s < {min_duration_sec}s).",
                    )
                )
                continue
            if max_duration_sec is not None and c.duration_sec > max_duration_sec:
                hard_skips.append(
                    TriageDecision(
                        video_id=c.video_id,
                        decision="skip",
                        category="vlog_promo",
                        relevance_score=0.1,
                        reason=f"Filtered out exceeding max duration ({c.duration_sec}s > {max_duration_sec}s).",
                    )
                )
                continue
            if since is not None and c.published_at is not None and c.published_at < since:
                hard_skips.append(
                    TriageDecision(
                        video_id=c.video_id,
                        decision="skip",
                        category="irrelevant",
                        relevance_score=0.0,
                        reason=f"Published before cutoff date ({c.published_at.isoformat()} < {since.isoformat()}).",
                    )
                )
                continue
            eligible.append(c)

        return eligible, hard_skips

    def estimate_cost(
        self,
        channel_slug: str,
        candidates: list[VideoCandidate],
        *,
        topic: str = DEFAULT_TRIAGE_TOPIC,
        min_duration_sec: int = 90,
        max_duration_sec: int | None = None,
        since: date | None = None,
        force: bool = False,
    ) -> CostEstimate:
        """Dry-run token & cost estimate for batched AI triage."""
        eligible, _ = self.prefilter_candidates(
            candidates,
            min_duration_sec=min_duration_sec,
            max_duration_sec=max_duration_sec,
            since=since,
        )
        tkey = _topic_key(topic)
        cached = (
            {} if force else self.store.get_triage_decisions(channel_slug, tkey, self.llm.model)
        )
        pending = [c for c in eligible if c.video_id not in cached]
        prompts: list[str] = []
        for i in range(0, len(pending), self.batch_size):
            batch = pending[i : i + self.batch_size]
            prompts.append(TRIAGE_SYSTEM_PROMPT + _build_batch_prompt(topic, batch))
        return estimate_pipeline_cost(
            self.llm.model,
            prompts,
            expected_output_tokens_per_call=900,
        )

    def triage(
        self,
        channel_slug: str,
        candidates: list[VideoCandidate],
        *,
        topic: str = DEFAULT_TRIAGE_TOPIC,
        min_relevance: float = 0.6,
        max_keep: int | None = None,
        min_duration_sec: int = 90,
        max_duration_sec: int | None = None,
        since: date | None = None,
        force: bool = False,
    ) -> tuple[list[VideoCandidate], list[TriageDecision], TriageSummary]:
        """Classify candidates in batches and return kept VideoCandidates + full audit decisions."""
        eligible, hard_skips = self.prefilter_candidates(
            candidates,
            min_duration_sec=min_duration_sec,
            max_duration_sec=max_duration_sec,
            since=since,
        )

        tkey = _topic_key(topic)
        cached = (
            {} if force else self.store.get_triage_decisions(channel_slug, tkey, self.llm.model)
        )

        decisions_by_id: dict[str, TriageDecision] = {d.video_id: d for d in hard_skips}
        pending: list[VideoCandidate] = []
        from_cache = 0

        for c in eligible:
            if c.video_id in cached:
                decisions_by_id[c.video_id] = cached[c.video_id]
                from_cache += 1
            else:
                pending.append(c)

        newly_classified: list[TriageDecision] = []
        for i in range(0, len(pending), self.batch_size):
            batch = pending[i : i + self.batch_size]
            res = self.llm.generate_structured(
                system_prompt=TRIAGE_SYSTEM_PROMPT,
                user_prompt=_build_batch_prompt(topic, batch),
                response_model=TriageBatchResult,
            )
            returned_map = {d.video_id: d for d in res.decisions}
            for c in batch:
                decision = returned_map.get(c.video_id)
                if decision is None:
                    decision = TriageDecision(
                        video_id=c.video_id,
                        decision="skip",
                        category="irrelevant",
                        relevance_score=0.0,
                        reason="Omitted from AI triage batch response; skipped conservatively.",
                    )
                decisions_by_id[c.video_id] = decision
                newly_classified.append(decision)

        if newly_classified:
            self.store.save_triage_decisions(channel_slug, tkey, self.llm.model, newly_classified)

        # Apply threshold & optional top-N cap while preserving candidate order.
        ordered_decisions: list[TriageDecision] = []
        passed_pairs: list[tuple[VideoCandidate, TriageDecision]] = []

        for c in candidates:
            d = decisions_by_id[c.video_id]
            if d.decision == "keep" and d.relevance_score < min_relevance:
                d = d.model_copy(
                    update={
                        "decision": "skip",
                        "reason": f"{d.reason} (score {d.relevance_score:.2f} < threshold {min_relevance:.2f})",
                    }
                )
            ordered_decisions.append(d)
            if d.decision == "keep":
                passed_pairs.append((c, d))

        if max_keep is not None and len(passed_pairs) > max_keep:
            # Keep the highest-relevance videos when capping count.
            top_ids = {
                c.video_id
                for c, _ in sorted(
                    passed_pairs,
                    key=lambda pair: (pair[1].relevance_score, pair[0].published_at or date.min),
                    reverse=True,
                )[:max_keep]
            }
            kept_candidates = [c for c, _ in passed_pairs if c.video_id in top_ids]
            adjusted: list[TriageDecision] = []
            for d in ordered_decisions:
                if d.decision == "keep" and d.video_id not in top_ids:
                    adjusted.append(
                        d.model_copy(
                            update={
                                "decision": "skip",
                                "reason": f"{d.reason} (outside top-{max_keep} relevance cap)",
                            }
                        )
                    )
                else:
                    adjusted.append(d)
            ordered_decisions = adjusted
        else:
            kept_candidates = [c for c, _ in passed_pairs]

        summary = TriageSummary(
            channel_slug=channel_slug,
            scanned=len(candidates),
            hard_filtered=len(hard_skips),
            evaluated_by_ai=len(pending),
            from_cache=from_cache,
            kept=len(kept_candidates),
            skipped=len(candidates) - len(kept_candidates),
            usage=self.llm.usage_summary(),
        )
        return kept_candidates, ordered_decisions, summary
