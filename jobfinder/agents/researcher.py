"""Researcher agent — company deep-dive using web search + LLM synthesis."""

from __future__ import annotations

import logging
from datetime import datetime

import httpx

from jobfinder.config import settings
from jobfinder.llm.client import OpenRouterClient
from jobfinder.llm.prompts import (
    RESEARCHER_SYSTEM,
    RESEARCHER_USER,
    RESEARCHER_QUERY_GEN_SYSTEM,
    RESEARCHER_QUERY_GEN_USER,
)
from jobfinder.storage.database import Database
from jobfinder.storage.models import ResearchReport, UserProfile

log = logging.getLogger(__name__)

JINA_READER_URL = "https://r.jina.ai/"


class ResearcherAgent:
    """Performs deep company research using Serper search + Jina Reader + LLM synthesis."""

    def __init__(self, db: Database) -> None:
        self.db = db
        self.llm = OpenRouterClient(db)

    # ------------------------------------------------------------------
    # Default (hardcoded) queries — used when no profile is available
    # ------------------------------------------------------------------

    @staticmethod
    def _default_queries(company: str, role: str) -> list[str]:
        return [
            f"{company} company about",
            f"{company} engineering blog tech stack",
            f"{company} glassdoor reviews",
            f"{company} funding investors crunchbase",
            f"{company} {role} job description",
        ]

    # ------------------------------------------------------------------
    # Profile-aware query generation
    # ------------------------------------------------------------------

    async def _generate_research_queries(
        self, company: str, profile: UserProfile, num_queries: int = 5,
    ) -> list[str]:
        """Use the LLM to generate search queries tailored to the user's profile."""
        from jobfinder.embeddings.engine import EmbeddingEngine

        profile_text = EmbeddingEngine.profile_to_text(profile.model_dump())

        user_prompt = RESEARCHER_QUERY_GEN_USER.format(
            profile_text=profile_text,
            company=company,
            num_queries=num_queries,
        )
        messages = [
            {"role": "system", "content": RESEARCHER_QUERY_GEN_SYSTEM},
            {"role": "user", "content": user_prompt},
        ]

        try:
            response = await self.llm.chat(
                model=settings.curator_model,
                messages=messages,
                max_tokens=500,
                temperature=0.4,
            )
            result = self.llm.extract_json(response)
            if isinstance(result, list) and all(isinstance(q, str) for q in result):
                log.info("Generated %d profile-aware research queries", len(result))
                return result
        except Exception as e:
            log.warning("Profile-aware query generation failed: %s", e)

        # Fallback to hardcoded queries
        role = profile.desired_roles[0] if profile.desired_roles else "Software Engineer"
        return self._default_queries(company, role)

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    async def research_company(
        self,
        company: str,
        role: str = "Software Engineer",
        profile: UserProfile | None = None,
    ) -> ResearchReport:
        """Research a company and produce a structured report.

        Steps:
        1. Generate search queries (profile-aware if profile provided)
        2. Search for company info using Serper
        3. Scrape top URLs using Jina Reader (free, no API key)
        4. Synthesize with capable LLM (researcher_model)
        5. Save report to database
        """
        # Step 1: Generate search queries
        if profile is not None:
            search_queries = await self._generate_research_queries(company, profile)
        else:
            search_queries = self._default_queries(company, role)

        raw_data_parts: list[str] = []
        source_urls: list[str] = []

        for query in search_queries:
            results = await self._serper_search(query)
            for r in results:
                url = r.get("link", "")
                title = r.get("title", "")
                snippet = r.get("snippet", "")
                if url:
                    source_urls.append(url)
                raw_data_parts.append(f"### {title}\nURL: {url}\n{snippet}\n")

        # Step 3: Scrape top URLs via Jina Reader for deeper content
        scraped_content = await self._scrape_urls(source_urls[:3])
        if scraped_content:
            raw_data_parts.append("\n## Scraped Page Content\n")
            raw_data_parts.extend(scraped_content)

        # Step 4: Synthesize with LLM
        raw_data = "\n".join(raw_data_parts)

        # Truncate if too long (LLM context window)
        if len(raw_data) > 15000:
            raw_data = raw_data[:15000] + "\n\n[... truncated for length]"

        # Build optional profile section for the synthesis prompt
        profile_section = ""
        if profile is not None:
            from jobfinder.embeddings.engine import EmbeddingEngine
            profile_section = (
                f"\n## Candidate Profile\n"
                f"{EmbeddingEngine.profile_to_text(profile.model_dump())}\n\n"
                f"Emphasize aspects most relevant to this candidate's background.\n\n"
            )

        user_prompt = RESEARCHER_USER.format(
            company=company,
            role=role,
            profile_section=profile_section,
            raw_data=raw_data,
        )

        messages = [
            {"role": "system", "content": RESEARCHER_SYSTEM},
            {"role": "user", "content": user_prompt},
        ]

        try:
            response = await self.llm.chat(
                model=settings.researcher_model,
                messages=messages,
                max_tokens=3000,
                temperature=0.4,
            )
            report_markdown = self.llm.extract_content(response)
        except Exception as e:
            log.error("LLM synthesis failed: %s", e)
            report_markdown = f"# Research Report: {company}\n\n*LLM synthesis failed: {e}*\n\n## Raw Data\n{raw_data[:3000]}"

        # Step 5: Save and return
        report = ResearchReport(
            company=company,
            report_markdown=report_markdown,
            source_urls=source_urls,
            created_at=datetime.now(),
        )

        self._save_report(report)

        return report

    async def _serper_search(self, query: str) -> list[dict]:
        """Search using Serper.dev API. Returns list of organic results."""
        if not settings.serper_api_key:
            log.warning("Serper API key not set, skipping search")
            return []

        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                response = await client.post(
                    "https://google.serper.dev/search",
                    headers={
                        "X-API-KEY": settings.serper_api_key,
                        "Content-Type": "application/json",
                    },
                    json={"q": query, "num": 5},
                )
                response.raise_for_status()
                data = response.json()
                return data.get("organic", [])
        except httpx.HTTPError as e:
            log.warning("Serper search failed for '%s': %s", query, e)
            return []

    async def _scrape_urls(self, urls: list[str]) -> list[str]:
        """Scrape URLs using Jina Reader (free, no API key needed).

        Jina Reader converts any URL to clean markdown via
        ``https://r.jina.ai/{url}``.
        """
        scraped: list[str] = []
        async with httpx.AsyncClient(timeout=15.0) as client:
            for url in urls:
                try:
                    response = await client.get(
                        f"{JINA_READER_URL}{url}",
                        headers={"Accept": "text/markdown"},
                    )
                    response.raise_for_status()
                    content = response.text
                    if len(content) > 3000:
                        content = content[:3000] + "\n[... truncated]"
                    scraped.append(f"### Scraped: {url}\n{content}\n")
                except Exception as e:
                    log.debug("Jina Reader failed for %s: %s", url, e)
                    continue
        return scraped

    def _save_report(self, report: ResearchReport) -> None:
        """Save research report to database and optionally to file."""
        import json
        with self.db._connect() as conn:
            conn.execute(
                """INSERT INTO research_reports (company, report_markdown, source_urls, created_at)
                   VALUES (?, ?, ?, ?)""",
                (
                    report.company,
                    report.report_markdown,
                    json.dumps(report.source_urls),
                    report.created_at.isoformat(),
                ),
            )

        # Also save to data/reports/ directory
        reports_dir = settings.data_dir / "reports"
        reports_dir.mkdir(exist_ok=True)
        filename = f"{report.company.lower().replace(' ', '_')}_{report.created_at.strftime('%Y%m%d')}.md"
        (reports_dir / filename).write_text(report.report_markdown, encoding="utf-8")

        log.info("Research report saved for %s", report.company)
