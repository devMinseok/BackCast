"""Video, transcript, and citation grounding models."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

from backcast.models.market import MarketRegimeSnapshot

VideoCategory = Literal[
    "stock_analysis",
    "macro_outlook",
    "investing_philosophy",
    "portfolio_strategy",
    "earnings_review",
    "news_recap",
    "vlog_promo",
    "shorts_clip",
    "irrelevant",
]


class VideoCandidate(BaseModel):
    """Lightweight video metadata scanned before fetching transcripts."""

    video_id: str
    title: str
    url: str
    published_at: date | None = None
    duration_sec: int = Field(default=0, ge=0)
    view_count: int | None = None
    channel_title: str | None = None
    description_snippet: str = ""


class TriageDecision(BaseModel):
    """AI pre-filter verdict determining whether a video is worth ingesting."""

    video_id: str
    decision: Literal["keep", "skip"]
    category: VideoCategory
    relevance_score: float = Field(ge=0.0, le=1.0)
    reason: str = Field(min_length=1)


class TriageBatchResult(BaseModel):
    """Structured LLM output for a batch of video candidates."""

    decisions: list[TriageDecision] = Field(default_factory=list)


class TranscriptSegment(BaseModel):
    """Timestamped transcript segment."""

    start_sec: float = Field(ge=0.0)
    duration_sec: float = Field(default=0.0, ge=0.0)
    text: str


class Citation(BaseModel):
    """Verifiable pointer back to the exact video timestamp and quote."""

    video_id: str
    timestamp_sec: float = Field(default=0.0, ge=0.0)
    quote: str = Field(min_length=1)

    @property
    def youtube_url(self) -> str:
        t = int(self.timestamp_sec)
        return f"https://www.youtube.com/watch?v={self.video_id}&t={t}s"


class VideoRecord(BaseModel):
    """Ingested YouTube video with timestamped transcript and publish-date market context."""

    video_id: str
    channel_slug: str
    channel_title: str | None = None
    title: str
    published_at: date
    url: str
    duration_sec: int = Field(default=0, ge=0)
    language: str = "en"
    transcript: list[TranscriptSegment] = Field(default_factory=list)
    market_regime: MarketRegimeSnapshot | None = None

    def formatted_transcript(self, max_chars: int | None = None) -> str:
        """Render transcript with [MM:SS] markers for grounded LLM extraction."""
        lines: list[str] = []
        total = 0
        for seg in self.transcript:
            mins = int(seg.start_sec // 60)
            secs = int(seg.start_sec % 60)
            line = f"[{mins:02d}:{secs:02d}] {seg.text.strip()}"
            if max_chars is not None and total + len(line) > max_chars:
                break
            lines.append(line)
            total += len(line) + 1
        return "\n".join(lines)
