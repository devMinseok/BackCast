"""SQLite checkpoint & cache store for idempotent, resumable pipelines."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, date, datetime
from pathlib import Path

from backcast.models import PricePoint, TriageDecision, VideoExtractionResult, VideoRecord

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS videos (
    video_id TEXT NOT NULL,
    channel_slug TEXT NOT NULL,
    published_at TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (channel_slug, video_id)
);

CREATE TABLE IF NOT EXISTS extractions (
    channel_slug TEXT NOT NULL,
    video_id TEXT NOT NULL,
    model_name TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (channel_slug, video_id, model_name)
);

CREATE TABLE IF NOT EXISTS price_cache (
    provider TEXT NOT NULL,
    ticker TEXT NOT NULL,
    price_date TEXT NOT NULL,
    close REAL NOT NULL,
    adjusted_close REAL,
    volume INTEGER,
    PRIMARY KEY (provider, ticker, price_date)
);

CREATE INDEX IF NOT EXISTS idx_price_cache_lookup
    ON price_cache (provider, ticker, price_date);

CREATE TABLE IF NOT EXISTS triage_cache (
    channel_slug TEXT NOT NULL,
    video_id TEXT NOT NULL,
    topic_key TEXT NOT NULL,
    model_name TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (channel_slug, video_id, topic_key, model_name)
);

CREATE TABLE IF NOT EXISTS youtube_fetch_log (
    attempted_at REAL NOT NULL,
    video_id TEXT NOT NULL,
    blocked INTEGER NOT NULL DEFAULT 0
);
"""


class CheckpointStore:
    """Zero-infra SQLite store for video records, LLM extraction checkpoints, and price cache."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)

    # --- Videos ---

    def save_video(self, video: VideoRecord) -> None:
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO videos (video_id, channel_slug, published_at, payload_json, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(channel_slug, video_id) DO UPDATE SET
                    published_at = excluded.published_at,
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (
                    video.video_id,
                    video.channel_slug,
                    video.published_at.isoformat(),
                    video.model_dump_json(),
                    now,
                ),
            )

    def has_video(self, channel_slug: str, video_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM videos WHERE channel_slug = ? AND video_id = ?",
                (channel_slug, video_id),
            ).fetchone()
            return row is not None

    def list_videos(self, channel_slug: str) -> list[VideoRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT payload_json FROM videos
                WHERE channel_slug = ?
                ORDER BY published_at ASC, video_id ASC
                """,
                (channel_slug,),
            ).fetchall()
        return [VideoRecord.model_validate_json(row["payload_json"]) for row in rows]

    def list_channels(self) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT channel_slug FROM videos ORDER BY channel_slug ASC"
            ).fetchall()
        return [str(row["channel_slug"]) for row in rows]

    # --- YouTube request log (pacing, daily cap, block cooldown) ---

    def log_youtube_fetch(self, video_id: str, at: float, *, blocked: bool = False) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO youtube_fetch_log (attempted_at, video_id, blocked) VALUES (?, ?, ?)",
                (at, video_id, int(blocked)),
            )

    def youtube_fetches_since(self, since: float) -> list[tuple[float, bool]]:
        """Return (attempted_at, blocked) rows newer than `since`, oldest first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT attempted_at, blocked FROM youtube_fetch_log "
                "WHERE attempted_at > ? ORDER BY attempted_at ASC",
                (since,),
            ).fetchall()
        return [(float(r["attempted_at"]), bool(r["blocked"])) for r in rows]

    # --- Per-video LLM extraction checkpoints ---

    def save_extraction(
        self,
        channel_slug: str,
        video_id: str,
        model_name: str,
        result: VideoExtractionResult,
    ) -> None:
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO extractions (channel_slug, video_id, model_name, payload_json, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(channel_slug, video_id, model_name) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (channel_slug, video_id, model_name, result.model_dump_json(), now),
            )

    def get_extraction(
        self, channel_slug: str, video_id: str, model_name: str
    ) -> VideoExtractionResult | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT payload_json FROM extractions
                WHERE channel_slug = ? AND video_id = ? AND model_name = ?
                """,
                (channel_slug, video_id, model_name),
            ).fetchone()
        if row is None:
            return None
        return VideoExtractionResult.model_validate_json(row["payload_json"])

    # --- Market price history cache ---

    def save_prices(self, provider: str, ticker: str, points: list[PricePoint]) -> None:
        if not points:
            return
        rows = [
            (
                provider,
                ticker.upper(),
                p.date.isoformat(),
                p.close,
                p.adjusted_close,
                p.volume,
            )
            for p in points
        ]
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO price_cache (provider, ticker, price_date, close, adjusted_close, volume)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(provider, ticker, price_date) DO UPDATE SET
                    close = excluded.close,
                    adjusted_close = excluded.adjusted_close,
                    volume = excluded.volume
                """,
                rows,
            )

    def get_prices(self, provider: str, ticker: str, start: date, end: date) -> list[PricePoint]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT price_date, close, adjusted_close, volume
                FROM price_cache
                WHERE provider = ? AND ticker = ? AND price_date BETWEEN ? AND ?
                ORDER BY price_date ASC
                """,
                (provider, ticker.upper(), start.isoformat(), end.isoformat()),
            ).fetchall()
        return [
            PricePoint(
                date=date.fromisoformat(row["price_date"]),
                close=float(row["close"]),
                adjusted_close=(
                    float(row["adjusted_close"]) if row["adjusted_close"] is not None else None
                ),
                volume=int(row["volume"]) if row["volume"] is not None else None,
            )
            for row in rows
        ]

    def export_metadata_summary(self) -> str:
        with self._connect() as conn:
            v_count = conn.execute("SELECT COUNT(*) FROM videos").fetchone()[0]
            e_count = conn.execute("SELECT COUNT(*) FROM extractions").fetchone()[0]
            p_count = conn.execute("SELECT COUNT(*) FROM price_cache").fetchone()[0]
        return json.dumps(
            {"videos": v_count, "extractions": e_count, "cached_price_points": p_count}
        )

    # --- AI Triage decisions cache ---

    def save_triage_decisions(
        self,
        channel_slug: str,
        topic_key: str,
        model_name: str,
        decisions: list[TriageDecision],
    ) -> None:
        if not decisions:
            return
        now = datetime.now(UTC).isoformat()
        rows = [
            (channel_slug, d.video_id, topic_key, model_name, d.model_dump_json(), now)
            for d in decisions
        ]
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO triage_cache (
                    channel_slug, video_id, topic_key, model_name, payload_json, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(channel_slug, video_id, topic_key, model_name) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                rows,
            )

    def get_triage_decisions(
        self,
        channel_slug: str,
        topic_key: str,
        model_name: str,
    ) -> dict[str, TriageDecision]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT video_id, payload_json FROM triage_cache
                WHERE channel_slug = ? AND topic_key = ? AND model_name = ?
                """,
                (channel_slug, topic_key, model_name),
            ).fetchall()
        return {
            str(row["video_id"]): TriageDecision.model_validate_json(row["payload_json"])
            for row in rows
        }
