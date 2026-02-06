"""Tests for jobfinder.agents.scout."""

import json

import pytest

from jobfinder.agents.scout import ScoutAgent
from jobfinder.storage.models import UserProfile


def test_generate_queries(tmp_db, sample_profile):
    """Test query generation from profile."""
    scout = ScoutAgent(tmp_db)
    queries = scout.generate_queries(sample_profile)

    # Should include base roles
    assert "Backend Engineer" in queries
    assert "Python Developer" in queries

    # Should include role + skill combos
    assert any("Backend Engineer" in q and "Python" in q for q in queries)

    # Should include custom queries
    assert "Python startup remote" in queries

    # Should not have duplicates
    assert len(queries) == len(set(queries))


def test_load_profile(tmp_db, sample_profile_path, monkeypatch):
    """Test profile loading."""
    monkeypatch.setattr("jobfinder.agents.scout.settings.profile_path", sample_profile_path)

    scout = ScoutAgent(tmp_db)
    profile = scout.load_profile()

    assert profile.desired_roles == ["Backend Engineer", "Python Developer"]
    assert "Python" in profile.skills


def test_load_profile_missing(tmp_db, tmp_path, monkeypatch):
    """Test that missing profile raises FileNotFoundError."""
    monkeypatch.setattr("jobfinder.agents.scout.settings.profile_path", tmp_path / "nonexistent.json")

    scout = ScoutAgent(tmp_db)
    with pytest.raises(FileNotFoundError, match="profile"):
        scout.load_profile()
