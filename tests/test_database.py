"""Tests for jobfinder.storage.database."""

from datetime import date, datetime

import pytest

from jobfinder.storage.database import Database
from jobfinder.storage.models import Job, JobSource, Recommendation, FeedbackEntry


def test_database_creation(tmp_path):
    """Test database creation and table initialization."""
    db = Database(tmp_path / "test.db")
    assert db.get_job_count() == 0
    assert db.get_source_counts() == {}
    assert db.get_total_cost() == 0.0


def test_insert_jobs(tmp_db, sample_jobs):
    """Test job insertion and deduplication."""
    # First insert
    count = tmp_db.insert_jobs(sample_jobs)
    assert count == 4
    assert tmp_db.get_job_count() == 4

    # Duplicate insert should be ignored
    count2 = tmp_db.insert_jobs(sample_jobs)
    assert count2 == 0
    assert tmp_db.get_job_count() == 4


def test_source_counts(tmp_db, sample_jobs):
    """Test source count breakdown."""
    tmp_db.insert_jobs(sample_jobs)
    counts = tmp_db.get_source_counts()
    assert counts["adzuna"] == 3
    assert counts["serper"] == 1


def test_get_unscored_jobs(tmp_db, sample_jobs):
    """Test fetching unscored jobs."""
    tmp_db.insert_jobs(sample_jobs)
    unscored = tmp_db.get_unscored_jobs()
    assert len(unscored) == 4
    # Each entry is (job_id, Job)
    assert all(isinstance(jid, int) for jid, _ in unscored)
    assert all(isinstance(j, Job) for _, j in unscored)


def test_upsert_buffer_and_get(tmp_db, sample_jobs):
    """Test candidate buffer upsert and retrieval."""
    tmp_db.insert_jobs(sample_jobs)
    today = date.today().isoformat()

    # Upsert some entries
    tmp_db.upsert_buffer([(1, 0.85, today), (3, 0.72, today)])

    buffer = tmp_db.get_buffer(batch_date=today)
    assert len(buffer) == 2
    # Should be ordered by score descending
    assert buffer[0][1].similarity_score >= buffer[1][1].similarity_score


def test_recommendations(tmp_db, sample_jobs):
    """Test recommendation insertion and retrieval."""
    tmp_db.insert_jobs(sample_jobs)

    rec = Recommendation(
        job_id=1, rank=1, rationale="Great match",
        concerns="None", intro_pitch="Hi there",
    )
    tmp_db.insert_recommendations([rec])

    recs = tmp_db.get_today_recommendations()
    assert len(recs) == 1
    r, j = recs[0]
    assert r.rank == 1
    assert r.rationale == "Great match"
    assert j.title == "Senior Python Developer"


def test_feedback(tmp_db, sample_jobs):
    """Test feedback insertion and retrieval."""
    tmp_db.insert_jobs(sample_jobs)

    entry = FeedbackEntry(job_id=1, signal="up")
    tmp_db.insert_feedback(entry)

    all_fb = tmp_db.get_all_feedback()
    assert len(all_fb) == 1
    assert all_fb[0].signal == "up"
    assert tmp_db.get_feedback_count() == 1


def test_llm_cost_tracking(tmp_db):
    """Test LLM cost logging and retrieval."""
    tmp_db.log_llm_cost("test-model", 100, 50, 0.001)
    tmp_db.log_llm_cost("test-model", 200, 100, 0.002)

    total = tmp_db.get_total_cost()
    assert abs(total - 0.003) < 1e-6


def test_get_job_by_id(tmp_db, sample_jobs):
    """Test fetching a job by ID."""
    tmp_db.insert_jobs(sample_jobs)

    job = tmp_db.get_job_by_id(1)
    assert job is not None
    assert job.title == "Senior Python Developer"

    missing = tmp_db.get_job_by_id(9999)
    assert missing is None
