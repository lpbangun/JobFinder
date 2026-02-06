import logging
from datetime import datetime

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from jobfinder.config import settings
from jobfinder.sources.base import BaseSource
from jobfinder.storage.models import Job, JobSource

log = logging.getLogger(__name__)


class AdzunaSource(BaseSource):
    """Fetch jobs from the Adzuna API."""

    BASE_URL = "https://api.adzuna.com/v1/api/jobs"

    @property
    def name(self) -> str:
        return "adzuna"

    async def fetch(self, queries: list[str], location: str = "") -> list[Job]:
        """
        For each query, hit the Adzuna search endpoint.
        GET {BASE_URL}/{country}/search/{page}
        Query params: app_id, app_key, what, where (if location), results_per_page=50

        Collect up to 2 pages per query (page 1 and page 2).
        Parse each result with _parse_job().
        Deduplicate by external_id before returning.
        Log the count fetched per query.

        If settings.adzuna_app_id or settings.adzuna_app_key is None, log a warning and return [].
        """
        if settings.adzuna_app_id is None or settings.adzuna_app_key is None:
            log.warning("Adzuna credentials not configured – skipping source")
            return []

        country = getattr(settings, "adzuna_country", "us")
        all_jobs: list[Job] = []

        async with httpx.AsyncClient(timeout=15.0) as client:
            for query in queries:
                query_jobs: list[Job] = []
                for page in (1, 2):
                    url = f"{self.BASE_URL}/{country}/search/{page}"
                    params: dict[str, str | int] = {
                        "app_id": settings.adzuna_app_id,
                        "app_key": settings.adzuna_app_key,
                        "what": query,
                        "results_per_page": 50,
                    }
                    if location:
                        params["where"] = location

                    try:
                        data = await self._fetch_page(client, url, params)
                    except httpx.HTTPError as exc:
                        log.error(
                            "Adzuna request failed for query=%r page=%d: %s",
                            query,
                            page,
                            exc,
                        )
                        continue

                    results = data.get("results", [])
                    for item in results:
                        try:
                            job = self._parse_job(item)
                            query_jobs.append(job)
                        except Exception:
                            log.exception("Failed to parse Adzuna item: %s", item.get("id"))

                log.info("Adzuna: fetched %d jobs for query=%r", len(query_jobs), query)
                all_jobs.extend(query_jobs)

        # Deduplicate by external_id, preserving first occurrence
        seen: set[str] = set()
        unique: list[Job] = []
        for job in all_jobs:
            if job.external_id not in seen:
                seen.add(job.external_id)
                unique.append(job)

        return unique

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type(httpx.HTTPError),
        reraise=True,
    )
    async def _fetch_page(self, client: httpx.AsyncClient, url: str, params: dict) -> dict:
        """Execute a single Adzuna API GET request with retry logic."""
        resp = await client.get(url, params=params)
        resp.raise_for_status()
        return resp.json()

    def _parse_job(self, item: dict) -> Job:
        """
        Map Adzuna API response item to our Job model.
        """
        posted_at: datetime | None = None
        created = item.get("created")
        if created:
            try:
                posted_at = datetime.fromisoformat(created)
            except (ValueError, TypeError):
                log.debug("Could not parse created date: %s", created)

        return Job(
            source=JobSource.adzuna,
            external_id=str(item["id"]),
            title=item.get("title", ""),
            company=item.get("company", {}).get("display_name", "Unknown"),
            location=item.get("location", {}).get("display_name", ""),
            url=item.get("redirect_url", ""),
            description=item.get("description", ""),
            salary_min=item.get("salary_min"),
            salary_max=item.get("salary_max"),
            posted_at=posted_at,
            raw_data=item,
        )
