"""Tests for jobfinder.feedback.loop."""

import numpy as np
import pytest

from jobfinder.feedback.loop import FeedbackLoop
from jobfinder.storage.models import Job, JobSource


def test_record_feedback(tmp_db, sample_jobs):
    """Test recording feedback signals."""
    tmp_db.insert_jobs(sample_jobs)
    loop = FeedbackLoop(tmp_db)

    loop.record_feedback(1, "up")
    assert tmp_db.get_feedback_count() == 1

    loop.record_feedback(2, "down")
    assert tmp_db.get_feedback_count() == 2


def test_record_feedback_invalid_signal(tmp_db, sample_jobs):
    """Test that invalid signals are rejected."""
    tmp_db.insert_jobs(sample_jobs)
    loop = FeedbackLoop(tmp_db)

    with pytest.raises(ValueError, match="Signal must be"):
        loop.record_feedback(1, "maybe")


def test_record_feedback_missing_job(tmp_db):
    """Test that feedback for nonexistent job is rejected."""
    loop = FeedbackLoop(tmp_db)

    with pytest.raises(ValueError, match="not found"):
        loop.record_feedback(9999, "up")


def test_extract_keywords(tmp_db):
    """Test keyword extraction from feedback."""
    # Insert jobs with overlapping titles
    jobs = [
        Job(source=JobSource.adzuna, external_id="1", title="Python Backend Engineer", company="Co1"),
        Job(source=JobSource.adzuna, external_id="2", title="Python Developer Remote", company="Co2"),
        Job(source=JobSource.adzuna, external_id="3", title="Java Enterprise Developer", company="Co3"),
        Job(source=JobSource.adzuna, external_id="4", title="Java Spring Developer", company="Co4"),
    ]
    tmp_db.insert_jobs(jobs)

    loop = FeedbackLoop(tmp_db)
    loop.record_feedback(1, "up")
    loop.record_feedback(2, "up")
    loop.record_feedback(3, "down")
    loop.record_feedback(4, "down")

    positive, negative = loop.extract_keywords()
    assert "python" in positive
    assert "java" in negative
