from pathlib import Path
from typing import Optional

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Paths ───────────────────────────────────────────────────────────
    data_dir: Path = Path("data")
    db_path: Path = Path("data/jobs.db")
    profile_path: Path = Path("data/profile.json")
    profile_embedding_path: Path = Path("data/profile.npy")

    # ── API keys ────────────────────────────────────────────────────────
    adzuna_app_id: Optional[str] = None
    adzuna_app_key: Optional[str] = None
    serper_api_key: Optional[str] = None
    openrouter_api_key: Optional[str] = None
    firecrawl_api_key: Optional[str] = None

    # ── Tuning knobs ────────────────────────────────────────────────────
    similarity_threshold: float = 0.35
    analyst_buffer_size: int = 50
    curator_top_n: int = 5
    research_interval_days: int = 5

    # ── Model names ─────────────────────────────────────────────────────
    curator_model: str = "minimax/minimax-m2.1"
    researcher_model: str = "x-ai/grok-4-1-fast"

    # ── Adzuna settings ─────────────────────────────────────────────────
    adzuna_country: str = "us"

    @model_validator(mode="after")
    def _resolve_paths(self) -> "Settings":
        # Make data_dir relative to the project root and ensure it exists
        self.data_dir = PROJECT_ROOT / self.data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)

        # Recompute derived paths relative to the resolved data_dir
        self.db_path = self.data_dir / "jobs.db"
        self.profile_path = self.data_dir / "profile.json"
        self.profile_embedding_path = self.data_dir / "profile.npy"

        return self


settings = Settings()
