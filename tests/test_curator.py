"""Tests for jobfinder.agents.curator."""

import json

import pytest
import respx
import httpx

from jobfinder.agents.curator import CuratorAgent
from jobfinder.storage.models import ScoredJob, JobSource, UserProfile


@pytest.mark.asyncio
@respx.mock
async def test_curator_rank(tmp_db, sample_profile, openrouter_response, monkeypatch):
    """Test curator ranking with mocked LLM response."""
    monkeypatch.setattr("jobfinder.llm.client.settings.openrouter_api_key", "test_key")

    # Insert sample jobs first
    from jobfinder.storage.models import Job
    jobs = [
        Job(source=JobSource.adzuna, external_id="1", title="Python Dev", company="Co1"),
        Job(source=JobSource.adzuna, external_id="2", title="React Dev", company="Co2"),
        Job(source=JobSource.serper, external_id="3", title="Backend Eng", company="Co3"),
    ]
    tmp_db.insert_jobs(jobs)

    candidates = [
        (1, ScoredJob(source=JobSource.adzuna, external_id="1", title="Python Dev", company="Co1", similarity_score=0.85)),
        (3, ScoredJob(source=JobSource.serper, external_id="3", title="Backend Eng", company="Co3", similarity_score=0.72)),
    ]

    respx.post("https://openrouter.ai/api/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=openrouter_response)
    )

    curator = CuratorAgent(tmp_db)
    recs = await curator.rank(sample_profile, candidates)

    assert len(recs) == 2
    assert recs[0].rank == 1
    assert recs[0].job_id == 1
    assert "Python" in recs[0].rationale


@pytest.mark.asyncio
async def test_curator_handles_llm_failure(tmp_db, sample_profile, monkeypatch):
    """Test that curator returns empty list on LLM failure."""
    monkeypatch.setattr("jobfinder.llm.client.settings.openrouter_api_key", None)

    curator = CuratorAgent(tmp_db)
    candidates = [
        (1, ScoredJob(source=JobSource.adzuna, external_id="1", title="Dev", company="Co", similarity_score=0.8)),
    ]

    recs = await curator.rank(sample_profile, candidates)
    assert recs == []
