import logging
import hashlib
from urllib.parse import urlparse

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from jobfinder.config import settings
from jobfinder.sources.base import BaseSource
from jobfinder.storage.models import Job, JobSource

log = logging.getLogger(__name__)

# Domains that are known job boards
JOB_BOARD_DOMAINS = {
    "lever.co", "greenhouse.io", "jobs.lever.co", "boards.greenhouse.io",
    "apply.workable.com", "jobs.ashbyhq.com", "careers.google.com",
    "linkedin.com", "indeed.com", "glassdoor.com", "angel.co",
    "wellfound.com", "workatastartup.com", "remotive.com",
    "weworkremotely.com", "ziprecruiter.com",
}

JOB_KEYWORDS = {"hiring", "careers", "job", "jobs", "apply", "position", "role", "engineer", "developer", "manager"}


class SerperSource(BaseSource):
    """Discover jobs via Google search using Serper.dev."""

    API_URL = "https://google.serper.dev/search"

    @property
    def name(self) -> str:
        return "serper"

    async def fetch(self, queries: list[str], location: str = "") -> list[Job]:
        """Search Google via Serper.dev for job listings.

        For each query, appends " jobs hiring" (if "job" is not already
        present), posts to the Serper API, and parses the organic results
        that look like job listings.  Results are deduplicated by
        ``external_id``.

        Parameters
        ----------
        queries:
            Search query strings.
        location:
            Optional location filter.

        Returns
        -------
        list[Job]
            Discovered job listings.
        """
        if settings.serper_api_key is None:
            log.warning("serper_api_key is not set -- skipping Serper source")
            return []

        seen_ids: set[str] = set()
        jobs: list[Job] = []

        headers = {
            "X-API-KEY": settings.serper_api_key,
            "Content-Type": "application/json",
        }

        async with httpx.AsyncClient(timeout=15.0) as client:
            for query in queries:
                # Append job-related terms if not already present
                if "job" not in query.lower():
                    modified_query = f"{query} jobs hiring"
                else:
                    modified_query = query

                body: dict = {"q": modified_query, "num": 20}
                if location:
                    body["gl"] = "us"
                    body["location"] = location

                try:
                    data = await self._search(client, headers, body)
                except httpx.HTTPError as exc:
                    log.error("Serper request failed for query %r: %s", modified_query, exc)
                    continue

                for result in data.get("organic", []):
                    if not self._looks_like_job(result):
                        continue

                    job = self._parse_result(result)
                    if job.external_id not in seen_ids:
                        seen_ids.add(job.external_id)
                        jobs.append(job)

        log.info("Serper source discovered %d jobs from %d queries", len(jobs), len(queries))
        return jobs

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type(httpx.HTTPError),
        reraise=True,
    )
    async def _search(self, client: httpx.AsyncClient, headers: dict, body: dict) -> dict:
        """Execute a single Serper API POST request with retry logic."""
        response = await client.post(self.API_URL, headers=headers, json=body)
        response.raise_for_status()
        return response.json()

    def _looks_like_job(self, result: dict) -> bool:
        """Return *True* if the result likely represents a job listing.

        A result is considered job-related when its URL domain belongs to a
        known job board **or** when any of the ``JOB_KEYWORDS`` appear in
        the title or snippet.
        """
        url = result.get("link", "")
        if url:
            parsed = urlparse(url)
            domain = parsed.hostname or ""
            # Strip leading "www." for a cleaner comparison
            domain = domain.removeprefix("www.")
            if domain in JOB_BOARD_DOMAINS:
                return True

        text = (result.get("title", "") + " " + result.get("snippet", "")).lower()
        return bool(JOB_KEYWORDS & set(text.split()))

    def _parse_result(self, result: dict) -> Job:
        """Convert a Serper organic result dict into a :class:`Job`."""
        url = result.get("link", "")
        return Job(
            source=JobSource.serper,
            external_id=hashlib.md5(url.encode()).hexdigest(),
            title=result.get("title", ""),
            company=self._extract_company(result),
            url=url,
            description=result.get("snippet", ""),
            raw_data=result,
        )

    def _extract_company(self, result: dict) -> str:
        """Best-effort extraction of the company name from a search result.

        Strategy
        --------
        1. Inspect the URL for known job-board path patterns
           (e.g. ``lever.co/COMPANY``, ``greenhouse.io/COMPANY``).
        2. Fall back to splitting the title on common separators
           (`` - ``, `` | ``, `` at ``).
        3. As a last resort, return the bare domain name.
        """
        url = result.get("link", "")
        title = result.get("title", "")

        # --- 1. URL-based extraction for known job boards ---
        if url:
            parsed = urlparse(url)
            domain = parsed.hostname or ""
            domain_clean = domain.removeprefix("www.")
            path_parts = [p for p in (parsed.path or "").split("/") if p]

            known_patterns = {
                "lever.co", "jobs.lever.co",
                "greenhouse.io", "boards.greenhouse.io",
                "apply.workable.com", "jobs.ashbyhq.com",
            }
            if domain_clean in known_patterns and path_parts:
                return path_parts[0].replace("-", " ").title()

        # --- 2. Title-based extraction ---
        for separator in (" - ", " | ", " at "):
            if separator in title:
                return title.split(separator)[-1].strip()

        # --- 3. Fallback to domain ---
        if url:
            parsed = urlparse(url)
            domain = parsed.hostname or ""
            domain = domain.removeprefix("www.")
            # Return the domain minus the TLD for readability
            parts = domain.split(".")
            if len(parts) >= 2:
                return parts[0].title()
            return domain

        return ""
