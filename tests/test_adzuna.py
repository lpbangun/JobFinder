"""Tests for jobfinder.sources.adzuna."""

import pytest
import respx
import httpx

from jobfinder.sources.adzuna import AdzunaSource
from jobfinder.storage.models import JobSource


@pytest.fixture
def adzuna_source():
    return AdzunaSource()


@pytest.mark.asyncio
async def test_adzuna_fetch_no_keys(adzuna_source, monkeypatch):
    """Test that fetch returns [] when API keys are not set."""
    monkeypatch.setattr("jobfinder.sources.adzuna.settings.adzuna_app_id", None)
    monkeypatch.setattr("jobfinder.sources.adzuna.settings.adzuna_app_key", None)

    result = await adzuna_source.fetch(["python developer"])
    assert result == []


@pytest.mark.asyncio
@respx.mock
async def test_adzuna_fetch_parses_jobs(adzuna_source, adzuna_api_response, monkeypatch):
    """Test that Adzuna results are properly parsed."""
    monkeypatch.setattr("jobfinder.sources.adzuna.settings.adzuna_app_id", "test_id")
    monkeypatch.setattr("jobfinder.sources.adzuna.settings.adzuna_app_key", "test_key")
    monkeypatch.setattr("jobfinder.sources.adzuna.settings.adzuna_country", "us")

    # Mock both page 1 and page 2
    respx.get(url__regex=r".*/search/1.*").mock(
        return_value=httpx.Response(200, json=adzuna_api_response)
    )
    respx.get(url__regex=r".*/search/2.*").mock(
        return_value=httpx.Response(200, json={"results": []})
    )

    jobs = await adzuna_source.fetch(["python developer"])

    assert len(jobs) == 2
    assert all(j.source == JobSource.adzuna for j in jobs)
    assert jobs[0].title == "Python Backend Engineer"
    assert jobs[0].company == "FinTech Inc"
    assert jobs[0].salary_min == 140000


@pytest.mark.asyncio
@respx.mock
async def test_adzuna_deduplication(adzuna_source, adzuna_api_response, monkeypatch):
    """Test that duplicate jobs are deduplicated."""
    monkeypatch.setattr("jobfinder.sources.adzuna.settings.adzuna_app_id", "test_id")
    monkeypatch.setattr("jobfinder.sources.adzuna.settings.adzuna_app_key", "test_key")
    monkeypatch.setattr("jobfinder.sources.adzuna.settings.adzuna_country", "us")

    # Same results on both pages
    respx.get(url__regex=r".*/search/.*").mock(
        return_value=httpx.Response(200, json=adzuna_api_response)
    )

    jobs = await adzuna_source.fetch(["python developer"])
    # Should deduplicate: 2 unique jobs even though returned twice (page 1 + page 2)
    assert len(jobs) == 2


@pytest.mark.asyncio
@respx.mock
async def test_adzuna_handles_http_error(adzuna_source, monkeypatch):
    """Test graceful handling of HTTP errors."""
    monkeypatch.setattr("jobfinder.sources.adzuna.settings.adzuna_app_id", "test_id")
    monkeypatch.setattr("jobfinder.sources.adzuna.settings.adzuna_app_key", "test_key")
    monkeypatch.setattr("jobfinder.sources.adzuna.settings.adzuna_country", "us")

    respx.get(url__regex=r".*").mock(
        return_value=httpx.Response(500)
    )

    # Should not raise, just return empty
    jobs = await adzuna_source.fetch(["python developer"])
    assert jobs == []
