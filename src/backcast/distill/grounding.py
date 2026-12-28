"""Automatic citation grounding verification against actual video transcripts.

Detects hallucinated quotes and timestamp mismatches in both English and Korean transcripts
(tolerant of auto-caption spacing/punctuation drift while catching fabricated quotes).
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

from backcast.models import Citation, VideoExtractionResult, VideoRecord

_COMPACT_RE = re.compile(r"[^0-9a-zA-Z가-힣]+")


class CitationCheckResult(BaseModel):
    """Verification outcome for a single Citation against its source VideoRecord."""

    item_type: Literal["heuristic", "checklist", "claim"]
    item_id: str
    video_id: str
    claimed_timestamp_sec: float
    quote: str
    verified: bool
    match_score: float = Field(ge=0.0, le=1.0)
    matched_timestamp_sec: float | None = None
    issue: str | None = None


class GroundingReport(BaseModel):
    """Aggregate citation grounding audit for a video extraction or channel."""

    total_citations: int = 0
    verified_count: int = 0
    unverified_count: int = 0
    grounding_rate_pct: float = 100.0
    issues: list[CitationCheckResult] = Field(default_factory=list)


def _compact(text: str) -> str:
    return _COMPACT_RE.sub("", text).lower()


def _char_ngrams(compact_text: str, n: int = 3) -> set[str]:
    if len(compact_text) < n:
        return {compact_text} if compact_text else set()
    return {compact_text[i : i + n] for i in range(len(compact_text) - n + 1)}


def _quote_match_score(quote_compact: str, haystack_compact: str) -> float:
    """Compute recall-oriented character n-gram match score (works across EN & KO)."""
    if not quote_compact or not haystack_compact:
        return 0.0
    if quote_compact in haystack_compact:
        return 1.0
    q_grams = _char_ngrams(quote_compact, 3)
    if not q_grams:
        return 0.0
    h_grams = _char_ngrams(haystack_compact, 3)
    overlap = len(q_grams & h_grams)
    return round(overlap / len(q_grams), 3)


def _find_best_segment_timestamp(
    quote_compact: str,
    video: VideoRecord,
    *,
    window_segments: int = 4,
) -> tuple[float, float | None]:
    """Locate the exact transcript segment timestamp matching `quote_compact`."""
    segs = video.transcript
    if not segs:
        return 0.0, None

    best_score = 0.0
    best_ts: float | None = None

    # 1. Prefer tight single-segment match so the returned timestamp is pinpoint accurate.
    for seg in segs:
        score = _quote_match_score(quote_compact, _compact(seg.text))
        if score > best_score:
            best_score = score
            best_ts = seg.start_sec
            if best_score >= 0.99:
                return best_score, best_ts

    # 2. Fall back to sliding multi-segment window for quotes spanning multiple captions.
    for start_idx in range(len(segs)):
        chunk = segs[start_idx : start_idx + window_segments]
        chunk_text = _compact(" ".join(s.text for s in chunk))
        score = _quote_match_score(quote_compact, chunk_text)
        if score > best_score:
            best_score = score
            best_ts = chunk[0].start_sec
            if best_score >= 0.99:
                break
    return best_score, best_ts


def verify_citation_against_video(
    citation: Citation,
    video: VideoRecord,
    *,
    item_type: Literal["heuristic", "checklist", "claim"],
    item_id: str,
    window_sec: float = 90.0,
    min_match_score: float = 0.65,
) -> CitationCheckResult:
    """Check whether `citation.quote` actually appears in `video.transcript` near its timestamp."""
    if citation.video_id != video.video_id:
        return CitationCheckResult(
            item_type=item_type,
            item_id=item_id,
            video_id=citation.video_id,
            claimed_timestamp_sec=citation.timestamp_sec,
            quote=citation.quote,
            verified=False,
            match_score=0.0,
            issue=f"video_id mismatch (expected {video.video_id})",
        )

    quote_compact = _compact(citation.quote)
    if len(quote_compact) < 4:
        return CitationCheckResult(
            item_type=item_type,
            item_id=item_id,
            video_id=citation.video_id,
            claimed_timestamp_sec=citation.timestamp_sec,
            quote=citation.quote,
            verified=False,
            match_score=0.0,
            issue="quote too short to verify against transcript",
        )

    # 1. Check local window around claimed timestamp.
    lo = max(0.0, citation.timestamp_sec - window_sec)
    hi = citation.timestamp_sec + window_sec
    near_segs = [s for s in video.transcript if lo <= s.start_sec <= hi]
    near_text = _compact(" ".join(s.text for s in near_segs))
    near_score = _quote_match_score(quote_compact, near_text)
    if near_score >= min_match_score:
        return CitationCheckResult(
            item_type=item_type,
            item_id=item_id,
            video_id=citation.video_id,
            claimed_timestamp_sec=citation.timestamp_sec,
            quote=citation.quote,
            verified=True,
            match_score=near_score,
            matched_timestamp_sec=citation.timestamp_sec,
        )

    # 2. Fallback: search entire transcript to distinguish timestamp drift vs fabricated quote.
    full_score, matched_ts = _find_best_segment_timestamp(quote_compact, video)
    if full_score >= min_match_score and matched_ts is not None:
        return CitationCheckResult(
            item_type=item_type,
            item_id=item_id,
            video_id=citation.video_id,
            claimed_timestamp_sec=citation.timestamp_sec,
            quote=citation.quote,
            verified=False,
            match_score=full_score,
            matched_timestamp_sec=matched_ts,
            issue=(
                f"timestamp_mismatch: quote found near {int(matched_ts)}s "
                f"(claimed {int(citation.timestamp_sec)}s)"
            ),
        )

    return CitationCheckResult(
        item_type=item_type,
        item_id=item_id,
        video_id=citation.video_id,
        claimed_timestamp_sec=citation.timestamp_sec,
        quote=citation.quote,
        verified=False,
        match_score=max(near_score, full_score),
        matched_timestamp_sec=matched_ts,
        issue="quote_not_found in transcript (possible hallucination)",
    )


def verify_extraction_citations(
    extraction: VideoExtractionResult,
    video: VideoRecord,
    *,
    window_sec: float = 90.0,
    min_match_score: float = 0.65,
) -> GroundingReport:
    """Audit every citation inside a VideoExtractionResult against the source video transcript."""
    checks: list[CitationCheckResult] = []

    for h in extraction.heuristics:
        for cite in h.citations:
            checks.append(
                verify_citation_against_video(
                    cite,
                    video,
                    item_type="heuristic",
                    item_id=h.id,
                    window_sec=window_sec,
                    min_match_score=min_match_score,
                )
            )
    for ck in extraction.checklist_items:
        for cite in ck.citations:
            checks.append(
                verify_citation_against_video(
                    cite,
                    video,
                    item_type="checklist",
                    item_id=ck.id,
                    window_sec=window_sec,
                    min_match_score=min_match_score,
                )
            )
    for cl in extraction.claims:
        checks.append(
            verify_citation_against_video(
                cl.citation,
                video,
                item_type="claim",
                item_id=cl.id,
                window_sec=window_sec,
                min_match_score=min_match_score,
            )
        )

    total = len(checks)
    verified = sum(1 for c in checks if c.verified)
    issues = [c for c in checks if not c.verified]
    rate = round((verified / total) * 100.0, 1) if total > 0 else 100.0
    return GroundingReport(
        total_citations=total,
        verified_count=verified,
        unverified_count=len(issues),
        grounding_rate_pct=rate,
        issues=issues,
    )
