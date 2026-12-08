"""Runtime configuration for BackCast."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class BackCastSettings(BaseSettings):
    """Application settings loaded from environment variables or backcast.yaml."""

    model_config = SettingsConfigDict(
        env_prefix="BACKCAST_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    workspace: Path = Field(
        default=Path("./workspace"),
        description="Local workspace directory for SQLite cache and human-readable artifacts.",
    )
    llm_model: str = Field(
        default="gemini/gemini-2.5-flash",
        description="Default LiteLLM model identifier.",
    )
    llm_temperature: float = Field(
        default=0.1,
        ge=0.0,
        le=2.0,
        description="Sampling temperature for distillation and advisory calls.",
    )
    llm_max_retries: int = Field(
        default=2,
        ge=0,
        le=5,
        description="Validation retry count for structured LLM outputs.",
    )
    default_market: str = Field(
        default="US",
        description="Default market code when a claim does not specify one.",
    )
    horizons_days: list[int] = Field(
        default_factory=lambda: [30, 90, 180, 365],
        description="Forward holding horizons (in calendar days) for claim backtesting.",
    )

    @property
    def db_path(self) -> Path:
        return self.workspace / "backcast.sqlite3"

    def channel_dir(self, slug: str) -> Path:
        return self.workspace / "channels" / slug

    @classmethod
    def load(cls, config_file: Path | None = None, **overrides: Any) -> BackCastSettings:
        """Load settings merging optional YAML config, env vars, and explicit overrides."""
        yaml_data: dict[str, Any] = {}
        candidate = config_file or Path("backcast.yaml")
        if candidate.exists():
            loaded = yaml.safe_load(candidate.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                yaml_data = loaded
        merged = {**yaml_data, **{k: v for k, v in overrides.items() if v is not None}}
        return cls(**merged)
