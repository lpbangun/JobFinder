"""Tests for jobfinder.config module."""

import os
from pathlib import Path

from jobfinder.config import Settings


def test_settings_defaults():
    """Test that Settings loads with sensible defaults."""
    s = Settings()
    assert s.similarity_threshold == 0.35
    assert s.analyst_buffer_size == 50
    assert s.curator_top_n == 5
    assert s.adzuna_country == "us"
    assert s.curator_model == "minimax/minimax-m2.1"
    assert s.researcher_model == "x-ai/grok-4-1-fast"


def test_settings_data_dir_created(tmp_path):
    """Test that data directory is created by the validator."""
    s = Settings(data_dir=tmp_path / "custom_data")
    assert s.data_dir.exists()
    assert s.db_path == s.data_dir / "jobs.db"
    assert s.profile_path == s.data_dir / "profile.json"
    assert s.profile_embedding_path == s.data_dir / "profile.npy"


def test_settings_api_keys_default_none():
    """Test that API keys default to None."""
    s = Settings()
    assert s.adzuna_app_id is None
    assert s.serper_api_key is None
    assert s.openrouter_api_key is None
    assert s.firecrawl_api_key is None
