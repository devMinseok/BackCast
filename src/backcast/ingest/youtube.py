"""YouTube metadata + transcript ingestion with publish-date market regime tagging."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

from backcast.market.registry import MarketProviderRegistry
from backcast.models import MarketRegimeSnapshot, TranscriptSegment, VideoCandidate, VideoRecord
from backcast.storage.checkpoint import CheckpointStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IngestSummary:
    """Result summary of an ingestion run."""

    channel_slug: str
    discovered: int
    ingested: int
    skipped_cached: int
    skipped_no_transcript: int


def slugify_channel(text: str) -> str:
    """Normalize a channel name or URL handle into a filesystem-safe slug."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", text.strip().lower()).strip("_")
    return cleaned or "channel"


def _parse_upload_date(raw: str | None) -> date | None:
    if not raw or len(raw) < 8:
        return None
    try:
        return datetime.strptime(raw[:8], "%Y%m%d").date()
    except ValueError:
        return None


def fetch_transcript_segments(
    video_id: str,
    languages: list[str] | None = None,
) -> tuple[list[TranscriptSegment], str]:
    """Fetch timestamped transcript segments via youtube-transcript-api (supports v0.6+ & v1.0+)."""
    from youtube_transcript_api import YouTubeTranscriptApi

    langs = languages or ["en", "ko"]
    raw_items: list[Any] = []
    detected_lang = langs[0]

    api = YouTubeTranscriptApi()
    if hasattr(api, "fetch"):
        fetched = api.fetch(video_id, languages=langs)
        detected_lang = str(getattr(fetched, "language_code", langs[0]))
        raw_items = list(fetched)
    else:  # pragma: no cover - legacy youtube-transcript-api <1.0 fallback
        raw_items = list(YouTubeTranscriptApi.get_transcript(video_id, languages=langs))  # type: ignore[attr-defined]

    segments: list[TranscriptSegment] = []
    for item in raw_items:
        if isinstance(item, dict):
            text = str(item.get("text", "")).strip()
            start = float(item.get("start", 0.0))
            dur = float(item.get("duration", 0.0))
        else:
            text = str(getattr(item, "text", "")).strip()
            start = float(getattr(item, "start", 0.0))
            dur = float(getattr(item, "duration", 0.0))
        if text:
            segments.append(TranscriptSegment(start_sec=start, duration_sec=dur, text=text))
    return segments, detected_lang


def discover_youtube_videos(url: str, limit: int = 30) -> list[dict[str, Any]]:
    """Use yt-dlp to enumerate videos from a channel, playlist, or single video URL."""
    import yt_dlp

    ydl_opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": "in_playlist",
        "playlistend": limit,
        "ignoreerrors": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)

    if not info:
        return []

    entries = info.get("entries")
    if entries is None:
        return [info]

    results: list[dict[str, Any]] = []
    for entry in entries:
        if not entry:
            continue
        # Handle nested tabs (e.g. channel root URL returning Videos/Shorts tabs).
        if entry.get("_type") == "playlist" and entry.get("entries"):
            for sub in entry["entries"]:
                if sub and len(results) < limit:
                    results.append(sub)
        else:
            results.append(entry)
        if len(results) >= limit:
            break
    return results


def fetch_video_metadata(video_id: str) -> dict[str, Any]:
    """Fetch full metadata (including accurate upload_date) for a single YouTube video."""
    import yt_dlp

    url = f"https://www.youtube.com/watch?v={video_id}"
    with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True}) as ydl:
        info = ydl.extract_info(url, download=False)
    return dict(info or {})


class YouTubeIngestor:
    """Ingests YouTube videos, transcripts, and publish-date market regimes into SQLite."""

    def __init__(
        self,
        store: CheckpointStore,
        market_registry: MarketProviderRegistry,
        default_market: str = "US",
    ) -> None:
        self.store = store
        self.market_registry = market_registry
        self.default_market = default_market

    def scan_candidates(self, url: str, *, scan_limit: int = 150) -> list[VideoCandidate]:
        """Fast metadata-only scan of a channel/playlist without downloading transcripts."""
        entries = discover_youtube_videos(url, limit=scan_limit)
        candidates: list[VideoCandidate] = []
        seen: set[str] = set()
        for entry in entries:
            video_id = str(entry.get("id") or "").strip()
            if not video_id or video_id in seen:
                continue
            seen.add(video_id)
            desc = str(entry.get("description") or "").replace("\n", " ").strip()
            view_raw = entry.get("view_count")
            candidates.append(
                VideoCandidate(
                    video_id=video_id,
                    title=str(entry.get("title") or video_id),
                    url=f"https://www.youtube.com/watch?v={video_id}",
                    published_at=_parse_upload_date(entry.get("upload_date")),
                    duration_sec=int(entry.get("duration") or 0),
                    view_count=int(view_raw) if view_raw is not None else None,
                    channel_title=(
                        str(entry.get("channel") or entry.get("uploader"))
                        if (entry.get("channel") or entry.get("uploader"))
                        else None
                    ),
                    description_snippet=desc[:240],
                )
            )
        return candidates

    def ingest_candidates(
        self,
        candidates: list[VideoCandidate],
        *,
        channel_slug: str,
        languages: list[str] | None = None,
        attach_regime: bool = True,
        force: bool = False,
    ) -> IngestSummary:
        """Ingest transcripts & publish-date market regimes for pre-selected VideoCandidates."""
        slug = slugify_channel(channel_slug)
        ingested = 0
        skipped_cached = 0
        skipped_no_transcript = 0

        for cand in candidates:
            video_id = cand.video_id.strip()
            if not video_id:
                continue

            if not force and self.store.has_video(slug, video_id):
                skipped_cached += 1
                continue

            upload_date = cand.published_at
            title = cand.title
            duration = cand.duration_sec
            channel_title = cand.channel_title

            if upload_date is None:
                try:
                    full_meta = fetch_video_metadata(video_id)
                    upload_date = _parse_upload_date(full_meta.get("upload_date"))
                    title = str(full_meta.get("title") or title)
                    duration = int(full_meta.get("duration") or duration)
                    channel_title = (
                        str(full_meta.get("channel") or full_meta.get("uploader"))
                        if (full_meta.get("channel") or full_meta.get("uploader"))
                        else channel_title
                    )
                except Exception as exc:
                    logger.warning("Could not fetch metadata for %s: %s", video_id, exc)

            if upload_date is None:
                upload_date = date.today()

            try:
                segments, lang = fetch_transcript_segments(video_id, languages=languages)
            except Exception as exc:
                logger.info("No transcript available for %s: %s", video_id, exc)
                skipped_no_transcript += 1
                continue

            if not segments:
                skipped_no_transcript += 1
                continue

            regime: MarketRegimeSnapshot | None = None
            if attach_regime:
                regime = self._safe_regime(upload_date)

            record = VideoRecord(
                video_id=video_id,
                channel_slug=slug,
                channel_title=channel_title,
                title=title,
                published_at=upload_date,
                url=cand.url,
                duration_sec=duration,
                language=lang,
                transcript=segments,
                market_regime=regime,
            )
            self.store.save_video(record)
            ingested += 1

        return IngestSummary(
            channel_slug=slug,
            discovered=len(candidates),
            ingested=ingested,
            skipped_cached=skipped_cached,
            skipped_no_transcript=skipped_no_transcript,
        )

    def ingest_url(
        self,
        url: str,
        *,
        channel_slug: str,
        limit: int = 30,
        languages: list[str] | None = None,
        attach_regime: bool = True,
        force: bool = False,
    ) -> IngestSummary:
        """Discover and ingest videos from a channel, playlist, or video URL."""
        candidates = self.scan_candidates(url, scan_limit=limit)
        return self.ingest_candidates(
            candidates,
            channel_slug=channel_slug,
            languages=languages,
            attach_regime=attach_regime,
            force=force,
        )

    def _safe_regime(self, target_date: date) -> MarketRegimeSnapshot | None:
        try:
            provider = self.market_registry.get_for_market(self.default_market)
            return provider.get_market_regime(target_date)
        except Exception as exc:
            logger.warning("Failed to attach market regime for %s: %s", target_date, exc)
            return None
