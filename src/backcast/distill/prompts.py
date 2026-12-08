"""Prompt templates for two-stage investment knowledge distillation."""

from __future__ import annotations

from backcast.models import VideoExtractionResult, VideoRecord

PER_VIDEO_SYSTEM_PROMPT = """You are an elite quantitative research analyst and investment knowledge engineer.
Your job is to distill structured, citation-grounded investing intelligence from a YouTube finance video transcript.

STRICT RULES:
1. SIGNAL OVER NOISE: Ignore intros, sponsorships, jokes, vague hedging ("could go up or down"), and clickbait.
2. TEMPORAL AWARENESS: Pay close attention to the video's publish date and the market regime at that time.
3. CITATION GROUNDING: Every Heuristic, ChecklistItem, and DatedClaim MUST include a valid Citation containing:
   - exact `video_id`
   - `timestamp_sec` (converted from [MM:SS] in the transcript)
   - a short verbatim `quote` from the transcript supporting the item.
4. FOUR LAYERS TO EXTRACT:
   - `heuristics`: Timeless If-Then investing rules (mental models) the creator uses across market cycles.
   - `checklist_items`: Specific evaluation criteria the creator checks when analyzing a stock (with bullish_signal and red_flag).
   - `claims`: Concrete point-in-time directional calls (bullish, bearish, neutral, avoid) on specific tickers/ETFs/assets.
     - Always fill `ticker` with the canonical symbol if clearly identifiable (e.g. NVDA, AAPL, SPY, TLT), otherwise null.
     - Set `market` to the asset's market code (default "US"; use "KR", "CRYPTO", etc. when appropriate).
     - Extract `catalysts` and `invalidation_conditions` ("what would prove this view wrong?").
   - `style_observations` & `detected_biases`: Recurring analytical habits or cognitive blind spots (e.g., optimism bias on high-multiple growth, macro-overweighting).
5. Use concise, clean IDs like `h_<video_id>_1`, `c_<video_id>_1`, `cl_<video_id>_1`.
"""

CONSOLIDATION_SYSTEM_PROMPT = """You are a senior Chief Investment Officer synthesizing a creator's complete, unified Investment Playbook from multiple per-video extractions.

GOALS:
1. DEDUPLICATE & MERGE overlapping heuristics into 5-12 crisp, timeless, non-redundant mental models. Preserve the best supporting citations.
2. SYNTHESIZE a clean, scored Stock Evaluation Checklist of 5-10 items with normalized `weight` values (0.5 to 3.0) reflecting what the creator emphasizes most repeatedly.
3. DISTILL `investment_style`, `core_philosophy`, `tone_notes`, and `known_biases` honestly—including potential blind spots observed across videos.
4. Preserve verifiable `citations` on every Heuristic and ChecklistItem. Never fabricate video IDs or quotes.
5. Assign clean sequential IDs (`H1`, `H2`, ... for heuristics; `CK1`, `CK2`, ... for checklist items).
"""


def build_per_video_user_prompt(video: VideoRecord, max_transcript_chars: int = 36_000) -> str:
    """Build Stage-1 extraction user prompt with publish date and market regime context."""
    regime_text = (
        video.market_regime.summary_line() if video.market_regime else "Market regime unavailable"
    )
    transcript_text = video.formatted_transcript(max_chars=max_transcript_chars)
    return (
        f"CHANNEL_SLUG: {video.channel_slug}\n"
        f"VIDEO_ID: {video.video_id}\n"
        f"TITLE: {video.title}\n"
        f"PUBLISHED_AT: {video.published_at.isoformat()}\n"
        f"MARKET_REGIME_AT_PUBLISH: {regime_text}\n\n"
        "TIMESTAMPED TRANSCRIPT:\n"
        f"{transcript_text}"
    )


def build_consolidation_user_prompt(
    channel_slug: str,
    display_name: str,
    extractions: list[VideoExtractionResult],
) -> str:
    """Build Stage-2 consolidation prompt summarizing all per-video extractions."""
    lines: list[str] = [
        f"CHANNEL_SLUG: {channel_slug}",
        f"DISPLAY_NAME: {display_name}",
        f"SOURCE_VIDEO_COUNT: {len(extractions)}",
        "",
        "PER-VIDEO EXTRACTED HEURISTICS:",
    ]
    for ext in extractions:
        for h in ext.heuristics:
            lines.append(h.model_dump_json())

    lines.append("\nPER-VIDEO EXTRACTED CHECKLIST CANDIDATES:")
    for ext in extractions:
        for item in ext.checklist_items:
            lines.append(item.model_dump_json())

    lines.append("\nSTYLE OBSERVATIONS:")
    for ext in extractions:
        for obs in ext.style_observations:
            lines.append(f"- {obs}")

    lines.append("\nDETECTED BIASES:")
    for ext in extractions:
        for bias in ext.detected_biases:
            lines.append(f"- {bias}")

    return "\n".join(lines)
