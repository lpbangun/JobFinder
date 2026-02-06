"""Tests for jobfinder.storage.models."""

from datetime import datetime, date

from jobfinder.storage.models import (
    Job, JobSource, ScoredJob, Recommendation, FeedbackEntry,
    ResearchReport, UserProfile,
)


def test_job_creation():
    """Test basic Job model creation."""
    job = Job(
        source=JobSource.adzuna,
        external_id="123",
        title="Software Engineer",
        company="TestCo",
    )
    assert job.source == JobSource.adzuna
    assert job.external_id == "123"
    assert job.location == ""
    assert job.remote is False
    assert job.salary_min is None
    assert isinstance(job.discovered_at, datetime)


def test_job_source_enum():
    """Test JobSource enum values."""
    assert JobSource.adzuna.value == "adzuna"
    assert JobSource.serper.value == "serper"
    assert JobSource.wellfound.value == "wellfound"
    assert JobSource.yc_jobs.value == "yc_jobs"


def test_scored_job_extends_job():
    """Test ScoredJob inherits from Job."""
    sj = ScoredJob(
        source=JobSource.adzuna,
        external_id="456",
        title="Dev",
        company="Co",
        similarity_score=0.85,
    )
    assert sj.similarity_score == 0.85
    assert sj.title == "Dev"


def test_recommendation_defaults():
    """Test Recommendation default values."""
    rec = Recommendation(job_id=1, rank=1, rationale="Great match")
    assert rec.concerns == ""
    assert rec.intro_pitch == ""
    assert rec.batch_date == date.today()


def test_feedback_entry():
    """Test FeedbackEntry creation."""
    entry = FeedbackEntry(job_id=42, signal="up")
    assert entry.signal == "up"
    assert isinstance(entry.created_at, datetime)


def test_user_profile_serialization():
    """Test UserProfile serialization round-trip."""
    profile = UserProfile(
        desired_roles=["Backend Engineer"],
        skills=["Python", "Go"],
        remote_preference="remote_only",
    )
    data = profile.model_dump()
    restored = UserProfile(**data)
    assert restored.desired_roles == ["Backend Engineer"]
    assert restored.skills == ["Python", "Go"]
    assert restored.remote_preference == "remote_only"
    assert restored.negative_keywords == []


def test_research_report():
    """Test ResearchReport creation."""
    report = ResearchReport(
        company="TestCo",
        report_markdown="# Report\nSome content",
        source_urls=["https://example.com"],
    )
    assert report.company == "TestCo"
    assert len(report.source_urls) == 1
    assert isinstance(report.created_at, datetime)
