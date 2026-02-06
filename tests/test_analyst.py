"""Tests for jobfinder.agents.analyst."""

import json

import pytest

from jobfinder.agents.analyst import AnalystAgent
from jobfinder.storage.models import Job, JobSource, UserProfile


def test_job_to_text():
    """Test job-to-text conversion."""
    job = Job(
        source=JobSource.adzuna,
        external_id="1",
        title="Backend Engineer",
        company="TestCo",
        location="Remote",
        description="Build APIs with Python and FastAPI.",
    )
    text = AnalystAgent._job_to_text(job)
    assert "Backend Engineer" in text
    assert "TestCo" in text
    assert "Python" in text
    assert "Remote" in text


def test_hard_filters_salary():
    """Test salary hard filter."""
    profile = UserProfile(salary_minimum=100000)

    good_job = Job(source=JobSource.adzuna, external_id="1", title="Dev", company="Co", salary_max=150000)
    bad_job = Job(source=JobSource.adzuna, external_id="2", title="Dev", company="Co", salary_max=80000)
    no_salary_job = Job(source=JobSource.adzuna, external_id="3", title="Dev", company="Co")

    analyst = AnalystAgent.__new__(AnalystAgent)  # Skip __init__
    assert analyst._apply_hard_filters(good_job, profile) is True
    assert analyst._apply_hard_filters(bad_job, profile) is False
    assert analyst._apply_hard_filters(no_salary_job, profile) is True  # No salary = pass


def test_hard_filters_negative_keywords():
    """Test negative keyword filter."""
    profile = UserProfile(negative_keywords=["internship", "senior director"])

    good_job = Job(source=JobSource.adzuna, external_id="1", title="Software Engineer", company="Co", description="Great role")
    bad_job = Job(source=JobSource.adzuna, external_id="2", title="Internship Coordinator", company="Co", description="Manage interns")

    analyst = AnalystAgent.__new__(AnalystAgent)
    assert analyst._apply_hard_filters(good_job, profile) is True
    assert analyst._apply_hard_filters(bad_job, profile) is False
