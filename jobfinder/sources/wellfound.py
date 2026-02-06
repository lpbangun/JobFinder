"""Wellfound (formerly AngelList) job source — Playwright-based."""

import logging
import hashlib

from jobfinder.sources.base import BaseSource
from jobfinder.storage.models import Job, JobSource

log = logging.getLogger(__name__)


class WellfoundSource(BaseSource):
    """Scrape jobs from wellfound.com using Playwright."""

    BASE_URL = "https://wellfound.com/jobs"

    @property
    def name(self) -> str:
        return "wellfound"

    async def fetch(self, queries: list[str], location: str = "") -> list[Job]:
        """Fetch jobs from Wellfound by scraping search results.

        1. Try to import playwright.async_api — if import fails, log warning and return []
        2. Launch chromium (headless=True)
        3. For each query:
           a. Navigate to {BASE_URL}?role={query} (URL encode the query)
           b. Wait for the job listing elements to load (wait up to 10s)
           c. Extract job cards from the page
           d. For each card, extract: title, company, location, url
           e. Create Job objects with source=JobSource.wellfound
           f. external_id = md5 hash of the URL
        4. Close browser
        5. Deduplicate by external_id
        6. Return jobs

        Wrap everything in try/except to handle Playwright errors gracefully.
        If Playwright is not installed, just return [].
        """
        try:
            from playwright.async_api import async_playwright
        except ImportError:
            log.warning("Playwright not installed — skipping Wellfound source")
            return []

        jobs: list[Job] = []
        seen_ids: set[str] = set()

        try:
            async with async_playwright() as p:
                browser = await p.chromium.launch(headless=True)
                page = await browser.new_page()

                for query in queries:
                    try:
                        url = f"{self.BASE_URL}?role={query.replace(' ', '+')}"
                        await page.goto(url, wait_until="networkidle", timeout=15000)
                        await page.wait_for_timeout(2000)

                        # Extract job listings from the page
                        cards = await page.query_selector_all('[class*="styles_jobCard"], [data-test="JobCard"], .job-card, [class*="JobListing"]')

                        for card in cards:
                            try:
                                title_el = await card.query_selector('a[class*="title"], h2, [class*="jobTitle"]')
                                company_el = await card.query_selector('[class*="company"], [class*="Company"], span.company-name')
                                location_el = await card.query_selector('[class*="location"], [class*="Location"]')
                                link_el = await card.query_selector('a[href*="/jobs/"]')

                                title = await title_el.inner_text() if title_el else ""
                                company = await company_el.inner_text() if company_el else "Unknown"
                                loc = await location_el.inner_text() if location_el else ""
                                href = await link_el.get_attribute("href") if link_el else ""

                                if not title:
                                    continue

                                job_url = f"https://wellfound.com{href}" if href and not href.startswith("http") else href
                                ext_id = hashlib.md5(job_url.encode()).hexdigest()

                                if ext_id in seen_ids:
                                    continue
                                seen_ids.add(ext_id)

                                jobs.append(Job(
                                    source=JobSource.wellfound,
                                    external_id=ext_id,
                                    title=title.strip(),
                                    company=company.strip(),
                                    location=loc.strip(),
                                    url=job_url,
                                    remote="remote" in loc.lower() if loc else False,
                                ))
                            except Exception as e:
                                log.debug("Failed to parse Wellfound card: %s", e)
                                continue

                        log.info("Wellfound: found %d jobs for query '%s'", len(cards), query)

                    except Exception as e:
                        log.warning("Wellfound: failed to fetch query '%s': %s", query, e)
                        continue

                await browser.close()

        except Exception as e:
            log.warning("Wellfound scraper error: %s", e)

        return jobs
