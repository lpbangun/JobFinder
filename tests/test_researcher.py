"""Tests for jobfinder.agents.researcher."""

import json

import pytest
import respx
import httpx

from jobfinder.agents.researcher import ResearcherAgent, JINA_READER_URL


@pytest.mark.asyncio
@respx.mock
async def test_serper_search(tmp_db, monkeypatch):
    """Test researcher's Serper search method."""
    monkeypatch.setattr("jobfinder.agents.researcher.settings.serper_api_key", "test_key")

    respx.post("https://google.serper.dev/search").mock(
        return_value=httpx.Response(200, json={
            "organic": [
                {"title": "Test Company About", "link": "https://example.com", "snippet": "About page"},
            ]
        })
    )

    researcher = ResearcherAgent(tmp_db)
    results = await researcher._serper_search("test company about")

    assert len(results) == 1
    assert results[0]["title"] == "Test Company About"


@pytest.mark.asyncio
async def test_serper_search_no_key(tmp_db, monkeypatch):
    """Test that search returns [] without API key."""
    monkeypatch.setattr("jobfinder.agents.researcher.settings.serper_api_key", None)

    researcher = ResearcherAgent(tmp_db)
    results = await researcher._serper_search("test")
    assert results == []


@pytest.mark.asyncio
@respx.mock
async def test_research_company(tmp_db, monkeypatch):
    """Test full research pipeline with mocked APIs."""
    monkeypatch.setattr("jobfinder.agents.researcher.settings.serper_api_key", "test_key")
    monkeypatch.setattr("jobfinder.llm.client.settings.openrouter_api_key", "test_key")

    # Mock Serper
    respx.post("https://google.serper.dev/search").mock(
        return_value=httpx.Response(200, json={
            "organic": [
                {"title": "TestCo About", "link": "https://testco.com/about", "snippet": "TestCo is a fintech company"},
            ]
        })
    )

    # Mock Jina Reader
    respx.get(f"{JINA_READER_URL}https://testco.com/about").mock(
        return_value=httpx.Response(200, text="# TestCo\nWe are a fintech company.")
    )

    # Mock OpenRouter
    respx.post("https://openrouter.ai/api/v1/chat/completions").mock(
        return_value=httpx.Response(200, json={
            "choices": [{"message": {"content": "# Research Report\\n\\nTestCo is great."}}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 500},
        })
    )

    researcher = ResearcherAgent(tmp_db)
    result = await researcher.research_company("TestCo", "Backend Engineer")

    assert result.company == "TestCo"
    assert "TestCo" in result.report_markdown
    assert len(result.source_urls) > 0


# ── Jina Reader Tests ──────────────────────────────────────────────


@pytest.mark.asyncio
@respx.mock
async def test_scrape_urls_jina(tmp_db):
    """Test that Jina Reader scrapes URLs and returns markdown."""
    respx.get(f"{JINA_READER_URL}https://example.com/about").mock(
        return_value=httpx.Response(200, text="# About Us\nWe build great software.")
    )

    researcher = ResearcherAgent(tmp_db)
    result = await researcher._scrape_urls(["https://example.com/about"])

    assert len(result) == 1
    assert "About Us" in result[0]
    assert "https://example.com/about" in result[0]


@pytest.mark.asyncio
@respx.mock
async def test_scrape_urls_jina_failure(tmp_db):
    """Test that Jina Reader failures return empty list gracefully."""
    respx.get(f"{JINA_READER_URL}https://example.com/broken").mock(
        return_value=httpx.Response(500)
    )

    researcher = ResearcherAgent(tmp_db)
    result = await researcher._scrape_urls(["https://example.com/broken"])

    assert result == []


# ── Profile-Aware Query Generation Tests ───────────────────────────


@pytest.mark.asyncio
@respx.mock
async def test_generate_research_queries(tmp_db, sample_profile, monkeypatch):
    """Test profile-aware query generation via LLM."""
    monkeypatch.setattr("jobfinder.llm.client.settings.openrouter_api_key", "test_key")

    generated_queries = [
        "Stripe Python backend engineering",
        "Stripe fintech culture remote work",
        "Stripe engineer interview process",
        "Stripe funding valuation 2025",
        "Stripe API team tech stack",
    ]

    respx.post("https://openrouter.ai/api/v1/chat/completions").mock(
        return_value=httpx.Response(200, json={
            "choices": [{"message": {"content": json.dumps(generated_queries)}}],
            "usage": {"prompt_tokens": 200, "completion_tokens": 100},
        })
    )

    researcher = ResearcherAgent(tmp_db)
    queries = await researcher._generate_research_queries("Stripe", sample_profile)

    assert len(queries) == 5
    assert queries == generated_queries


@pytest.mark.asyncio
@respx.mock
async def test_research_company_with_profile(tmp_db, sample_profile, monkeypatch):
    """Test full research with profile: queries are profile-aware, synthesis includes profile context."""
    monkeypatch.setattr("jobfinder.agents.researcher.settings.serper_api_key", "test_key")
    monkeypatch.setattr("jobfinder.llm.client.settings.openrouter_api_key", "test_key")

    generated_queries = ["Stripe Python backend", "Stripe fintech culture"]

    # Mock OpenRouter — first call for query gen, second for synthesis
    llm_route = respx.post("https://openrouter.ai/api/v1/chat/completions")
    llm_route.side_effect = [
        httpx.Response(200, json={
            "choices": [{"message": {"content": json.dumps(generated_queries)}}],
            "usage": {"prompt_tokens": 200, "completion_tokens": 100},
        }),
        httpx.Response(200, json={
            "choices": [{"message": {"content": "# Stripe Report\n\nGreat fit for Python devs."}}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 500},
        }),
    ]

    # Mock Serper
    respx.post("https://google.serper.dev/search").mock(
        return_value=httpx.Response(200, json={
            "organic": [
                {"title": "Stripe Engineering", "link": "https://stripe.com/blog", "snippet": "Engineering at Stripe"},
            ]
        })
    )

    # Mock Jina Reader
    respx.get(f"{JINA_READER_URL}https://stripe.com/blog").mock(
        return_value=httpx.Response(200, text="# Stripe Engineering Blog\nWe use Python and Ruby.")
    )

    researcher = ResearcherAgent(tmp_db)
    result = await researcher.research_company("Stripe", profile=sample_profile)

    assert result.company == "Stripe"
    assert "Stripe" in result.report_markdown
    # Verify that LLM was called twice (query gen + synthesis)
    assert llm_route.call_count == 2
