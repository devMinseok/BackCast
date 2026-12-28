"""YouTube metadata + transcript ingestion with publish-date market regime tagging."""

from __future__ import annotations

import logging
import random
import re
import time
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

from backcast.market.registry import MarketProviderRegistry
from backcast.models import MarketRegimeSnapshot, TranscriptSegment, VideoCandidate, VideoRecord
from backcast.storage.checkpoint import CheckpointStore

logger = logging.getLogger(__name__)

DAY_SEC = 86_400.0
_sleep = time.sleep


@dataclass(frozen=True)
class FetchPolicy:
    """Per-video request limits. YouTube blocks IPs that call too often."""

    # 2026-12-28: 1-2 min gaps were blocked at the 6th video (two page loads each).
    min_delay_sec: float = 300.0
    max_delay_sec: float = 600.0
    daily_limit: int = 4  # attempts in any 24 h; a block also pauses everything for 24 h


def _is_block(exc: Exception) -> bool:
    from youtube_transcript_api import RequestBlocked

    text = str(exc).lower()
    return isinstance(exc, RequestBlocked) or any(
        s in text for s in ("429", "too many requests", "not a bot")
    )


@dataclass(frozen=True)
class IngestQueueStatus:
    """Progress & cooldown status for a channel's triaged ingestion queue."""

    channel_slug: str
    total_candidates: int
    already_ingested: int
    remaining_video_ids: tuple[str, ...]
    fetches_last_24h: int
    daily_limit: int
    blocked_in_last_24h: bool
    wait_seconds: float
    next_available_at: datetime | None
    estimated_days_remaining: float


@dataclass(frozen=True)
class IngestSummary:
    """Result summary of an ingestion run."""

    channel_slug: str
    discovered: int
    ingested: int
    skipped_cached: int
    skipped_no_transcript: int
    error_samples: tuple[str, ...] = ()
    skipped_no_date: int = 0
    stopped_reason: str | None = None  # set when the run ended early to protect the IP
    next_available_at: datetime | None = None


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
    http_client: Any = None,
) -> tuple[list[TranscriptSegment], str]:
    """Fetch timestamped transcript segments via youtube-transcript-api (supports v0.6+ & v1.0+)."""
    from youtube_transcript_api import YouTubeTranscriptApi

    langs = languages or ["en", "ko"]
    raw_items: list[Any] = []
    detected_lang = langs[0]

    api = YouTubeTranscriptApi(http_client=http_client) if http_client else YouTubeTranscriptApi()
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


_PUBLISH_DATE_RE = re.compile(r'"publishDate"\s*:\s*"(\d{4}-\d{2}-\d{2}[^"]*)"')


def _publish_date_from_html(html: str) -> date | None:
    match = _PUBLISH_DATE_RE.search(html)
    if not match:
        return None
    try:
        parsed = datetime.fromisoformat(match.group(1))
    except ValueError:
        return None
    return parsed.astimezone(UTC).date() if parsed.tzinfo else parsed.date()


def fetch_transcript_and_date(
    video_id: str,
    languages: list[str] | None = None,
) -> tuple[list[TranscriptSegment], str, date | None]:
    """Fetch the transcript and read the publish date off the same page, with no extra request."""
    import requests

    found: list[date] = []

    def read_date(response: Any, *_args: Any, **_kwargs: Any) -> None:
        if not found and (published := _publish_date_from_html(response.text)):
            found.append(published)

    session = requests.Session()
    session.hooks["response"].append(read_date)
    segments, lang = fetch_transcript_segments(video_id, languages, http_client=session)
    return segments, lang, found[0] if found else None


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


class YouTubeIngestor:
    """Ingests YouTube videos, transcripts, and publish-date market regimes into SQLite."""

    def __init__(
        self,
        store: CheckpointStore,
        market_registry: MarketProviderRegistry,
        default_market: str = "US",
        policy: FetchPolicy | None = None,
    ) -> None:
        self.policy = policy or FetchPolicy()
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

    def _refusal(self, *, now: float | None = None) -> str | None:
        """Why no further YouTube request may be made now, if any."""
        ts = time.time() if now is None else now
        recent = self.store.youtube_fetches_since(ts - DAY_SEC)
        if any(blocked for _, blocked in recent):
            return "YouTube blocked this IP within the last 24 h; not retrying yet"
        if len(recent) >= self.policy.daily_limit:
            return f"daily limit of {self.policy.daily_limit} videos reached"
        return None

    def next_available_wait_sec(self, *, now: float | None = None) -> float:
        """Seconds until the next YouTube fetch is permitted under daily cap / block cooldown."""
        ts = time.time() if now is None else now
        recent = self.store.youtube_fetches_since(ts - DAY_SEC)
        blocked_times = [t for t, blocked in recent if blocked]
        if blocked_times:
            return max(0.0, (max(blocked_times) + DAY_SEC + 5.0) - ts)
        if len(recent) >= self.policy.daily_limit:
            # Sliding 24h window frees one slot when the oldest relevant entry ages out.
            release_idx = len(recent) - self.policy.daily_limit
            return max(0.0, (recent[release_idx][0] + DAY_SEC + 5.0) - ts)
        return 0.0

    def queue_status(
        self,
        channel_slug: str,
        candidates: list[VideoCandidate],
        *,
        now: float | None = None,
    ) -> IngestQueueStatus:
        """Report remaining queue size, 24h quota usage, and next auto-resume timestamp."""
        slug = slugify_channel(channel_slug)
        ts = time.time() if now is None else now
        recent = self.store.youtube_fetches_since(ts - DAY_SEC)
        blocked = any(b for _, b in recent)
        wait_sec = self.next_available_wait_sec(now=ts)
        next_dt = datetime.fromtimestamp(ts + wait_sec, tz=UTC) if wait_sec > 0 else None

        remaining = [
            c.video_id
            for c in candidates
            if c.video_id and not self.store.has_video(slug, c.video_id)
        ]
        ingested_cnt = len(candidates) - len(remaining)
        est_days = round(len(remaining) / max(1, self.policy.daily_limit), 1)
        return IngestQueueStatus(
            channel_slug=slug,
            total_candidates=len(candidates),
            already_ingested=ingested_cnt,
            remaining_video_ids=tuple(remaining),
            fetches_last_24h=len(recent),
            daily_limit=self.policy.daily_limit,
            blocked_in_last_24h=blocked,
            wait_seconds=round(wait_sec, 1),
            next_available_at=next_dt,
            estimated_days_remaining=est_days,
        )

    def _pace(self) -> None:
        """Wait a random gap since the previous attempt, including one from an earlier run."""
        recent = self.store.youtube_fetches_since(time.time() - self.policy.max_delay_sec)
        if not recent:
            return
        gap = random.uniform(self.policy.min_delay_sec, self.policy.max_delay_sec)
        wait = recent[-1][0] + gap - time.time()
        if wait > 0:
            _sleep(wait)

    def ingest_candidates(
        self,
        candidates: list[VideoCandidate],
        *,
        channel_slug: str,
        languages: list[str] | None = None,
        attach_regime: bool = True,
        force: bool = False,
        auto_resume: bool = False,
        max_resume_cycles: int = 30,
    ) -> IngestSummary:
        """Ingest transcripts & publish-date market regimes for pre-selected VideoCandidates."""
        slug = slugify_channel(channel_slug)
        ingested = 0
        skipped_cached = 0
        skipped_no_transcript = 0
        error_samples: list[str] = []
        skipped_no_date = 0
        stopped_reason: str | None = None
        resume_cycles = 0

        for cand in candidates:
            video_id = cand.video_id.strip()
            if not video_id:
                continue

            if not force and self.store.has_video(slug, video_id):
                skipped_cached += 1
                continue

            stopped_reason = self._refusal()
            if stopped_reason:
                if auto_resume and resume_cycles < max_resume_cycles:
                    wait_sec = self.next_available_wait_sec()
                    if wait_sec > 0:
                        logger.info(
                            "Auto-resume sleeping %.0fs before next batch (%s)",
                            wait_sec,
                            stopped_reason,
                        )
                        _sleep(wait_sec)
                    resume_cycles += 1
                    stopped_reason = None
                else:
                    break

            self._pace()
            self.store.log_youtube_fetch(video_id, time.time())

            upload_date = cand.published_at
            title = cand.title
            duration = cand.duration_sec
            channel_title = cand.channel_title

            try:
                if upload_date is None:
                    segments, lang, upload_date = fetch_transcript_and_date(video_id, languages)
                else:
                    segments, lang = fetch_transcript_segments(video_id, languages=languages)
            except Exception as exc:
                if _is_block(exc):
                    self.store.log_youtube_fetch(video_id, time.time(), blocked=True)
                    stopped_reason = self._refusal()
                    break
                logger.info("No transcript available for %s: %s", video_id, exc)
                if len(error_samples) < 3:
                    first_line = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
                    error_samples.append(f"{video_id}: {type(exc).__name__} {first_line}".strip())
                skipped_no_transcript += 1
                continue

            if not segments:
                skipped_no_transcript += 1
                continue
            if upload_date is None:  # a guessed date would corrupt the backtest
                skipped_no_date += 1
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

        wait_after = self.next_available_wait_sec() if stopped_reason else 0.0
        next_avail = (
            datetime.fromtimestamp(time.time() + wait_after, tz=UTC) if wait_after > 0 else None
        )
        return IngestSummary(
            channel_slug=slug,
            discovered=len(candidates),
            ingested=ingested,
            skipped_cached=skipped_cached,
            skipped_no_transcript=skipped_no_transcript,
            error_samples=tuple(error_samples),
            skipped_no_date=skipped_no_date,
            stopped_reason=stopped_reason,
            next_available_at=next_avail,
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
