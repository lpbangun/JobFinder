"""Shared test fixtures for JobFinder test suite."""

import json
import tempfile
from pathlib import Path

import pytest

from jobfinder.storage.database import Database
from jobfinder.storage.models import Job, JobSource, UserProfile


@pytest.fixture
def tmp_db(tmp_path):
    """Create a temporary database for testing."""
    db_path = tmp_path / "test.db"
    return Database(db_path)


@pytest.fixture
def sample_profile() -> UserProfile:
    """Create a sample user profile for testing."""
    return UserProfile(
        desired_roles=["Backend Engineer", "Python Developer"],
        skills=["Python", "FastAPI", "PostgreSQL", "Docker"],
        preferred_locations=["San Francisco", "Remote"],
        remote_preference="flexible",
        salary_minimum=120000,
        experience_years=5,
        industries=["fintech", "SaaS"],
        company_size_preference="startup",
        negative_keywords=["senior director", "internship"],
        custom_search_queries=["Python startup remote"],
    )


@pytest.fixture
def sample_profile_path(tmp_path, sample_profile) -> Path:
    """Save sample profile to a temp file and return the path."""
    path = tmp_path / "profile.json"
    path.write_text(sample_profile.model_dump_json(indent=2), encoding="utf-8")
    return path


@pytest.fixture
def sample_jobs() -> list[Job]:
    """Create sample jobs for testing."""
    return [
        Job(
            source=JobSource.adzuna,
            external_id="adzuna_001",
            title="Senior Python Developer",
            company="TechCorp",
            location="San Francisco, CA",
            url="https://example.com/job1",
            description="We are looking for a senior Python developer to join our backend team. Experience with FastAPI and PostgreSQL required.",
            salary_min=130000,
            salary_max=180000,
            remote=True,
        ),
        Job(
            source=JobSource.adzuna,
            external_id="adzuna_002",
            title="Frontend React Developer",
            company="WebCo",
            location="New York, NY",
            url="https://example.com/job2",
            description="React developer needed for our web platform.",
            salary_min=110000,
            salary_max=150000,
        ),
        Job(
            source=JobSource.serper,
            external_id="serper_001",
            title="Backend Engineer",
            company="StartupXYZ",
            location="Remote",
            url="https://example.com/job3",
            description="Join our growing team building APIs with Python and Docker.",
            remote=True,
        ),
        Job(
            source=JobSource.adzuna,
            external_id="adzuna_003",
            title="Internship Program Coordinator",
            company="BigCorp",
            location="Chicago, IL",
            url="https://example.com/job4",
            description="Manage our internship program.",
            salary_min=50000,
            salary_max=65000,
        ),
    ]


@pytest.fixture
def adzuna_api_response():
    """Sample Adzuna API response."""
    return {
        "results": [
            {
                "id": "12345",
                "title": "Python Backend Engineer",
                "company": {"display_name": "FinTech Inc"},
                "location": {"display_name": "San Francisco, CA"},
                "redirect_url": "https://adzuna.com/job/12345",
                "description": "Build scalable Python microservices.",
                "salary_min": 140000,
                "salary_max": 190000,
                "created": "2025-01-15T10:30:00Z",
            },
            {
                "id": "12346",
                "title": "Full Stack Developer",
                "company": {"display_name": "WebStartup"},
                "location": {"display_name": "Remote"},
                "redirect_url": "https://adzuna.com/job/12346",
                "description": "Full stack role with React and Node.js.",
                "created": "2025-01-14T08:00:00Z",
            },
        ]
    }


@pytest.fixture
def serper_api_response():
    """Sample Serper.dev API response."""
    return {
        "organic": [
            {
                "title": "Backend Engineer at StartupABC - Lever",
                "link": "https://jobs.lever.co/startupABC/some-id",
                "snippet": "We're hiring a backend engineer to work on our Python APIs.",
            },
            {
                "title": "10 Best Coffee Shops in SF",
                "link": "https://blog.example.com/coffee",
                "snippet": "Discover the best coffee spots in the Bay Area.",
            },
            {
                "title": "Software Engineer - Apply Now | Greenhouse",
                "link": "https://boards.greenhouse.io/coolco/jobs/456",
                "snippet": "Join our engineering team. Python, Go, Kubernetes.",
            },
        ]
    }


@pytest.fixture
def openrouter_response():
    """Sample OpenRouter API response with curator ranking."""
    return {
        "choices": [
            {
                "message": {
                    "content": json.dumps([
                        {
                            "rank": 1,
                            "job_id": 1,
                            "rationale": "Strong match for Python backend skills.",
                            "concerns": "Salary range is on the lower end.",
                            "intro_pitch": "I'd love to bring my FastAPI expertise to your team.",
                        },
                        {
                            "rank": 2,
                            "job_id": 3,
                            "rationale": "Remote startup aligns with preferences.",
                            "concerns": "",
                            "intro_pitch": "Your Docker-based architecture matches my experience.",
                        },
                    ])
                }
            }
        ],
        "usage": {
            "prompt_tokens": 500,
            "completion_tokens": 200,
        },
    }
