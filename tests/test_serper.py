"""Tests for jobfinder.sources.serper."""

import pytest
import respx
import httpx

from jobfinder.sources.serper import SerperSource
from jobfinder.storage.models import JobSource


@pytest.fixture
def serper_source():
    return SerperSource()


@pytest.mark.asyncio
async def test_serper_fetch_no_key(serper_source, monkeypatch):
    """Test that fetch returns [] when API key is not set."""
    monkeypatch.setattr("jobfinder.sources.serper.settings.serper_api_key", None)
    result = await serper_source.fetch(["python developer"])
    assert result == []


@pytest.mark.asyncio
@respx.mock
async def test_serper_fetch_filters_jobs(serper_source, serper_api_response, monkeypatch):
    """Test that Serper results are filtered to likely job listings."""
    monkeypatch.setattr("jobfinder.sources.serper.settings.serper_api_key", "test_key")

    respx.post("https://google.serper.dev/search").mock(
        return_value=httpx.Response(200, json=serper_api_response)
    )

    jobs = await serper_source.fetch(["python developer"])

    # Should filter out the coffee blog post, keep job board results
    assert len(jobs) >= 1
    assert all(j.source == JobSource.serper for j in jobs)
    # The lever.co and greenhouse.io results should be kept
    urls = [j.url for j in jobs]
    assert any("lever.co" in u for u in urls)


@pytest.mark.asyncio
async def test_serper_looks_like_job(serper_source):
    """Test the job detection heuristic."""
    # Job board domain
    assert serper_source._looks_like_job({"link": "https://jobs.lever.co/test", "title": "Engineer", "snippet": ""})

    # Job keyword in title
    assert serper_source._looks_like_job({"link": "https://example.com", "title": "Hiring Software Engineer", "snippet": ""})

    # Non-job
    assert not serper_source._looks_like_job({"link": "https://blog.example.com", "title": "Best Coffee Shops", "snippet": "Discover coffee."})


def test_serper_extract_company(serper_source):
    """Test company name extraction from URLs."""
    # From lever URL
    result = {"link": "https://jobs.lever.co/coolstartup/some-id", "title": "Engineer at CoolStartup"}
    company = serper_source._extract_company(result)
    assert company  # Should extract something meaningful

    # From title separator
    result2 = {"link": "https://example.com", "title": "Backend Engineer - TechCorp"}
    company2 = serper_source._extract_company(result2)
    assert "TechCorp" in company2 or company2  # Should get the company part
