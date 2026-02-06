"""Y Combinator Work at a Startup job source — Playwright-based."""

import logging
import hashlib

from jobfinder.sources.base import BaseSource
from jobfinder.storage.models import Job, JobSource

log = logging.getLogger(__name__)


class YCJobsSource(BaseSource):
    """Scrape jobs from workatastartup.com using Playwright."""

    BASE_URL = "https://www.workatastartup.com/jobs"

    @property
    def name(self) -> str:
        return "yc_jobs"

    async def fetch(self, queries: list[str], location: str = "") -> list[Job]:
        """Fetch jobs from Work at a Startup.

        1. Try to import playwright.async_api — if fails, log warning return []
        2. Launch chromium headless
        3. For each query:
           a. Navigate to {BASE_URL}?query={query}
           b. Wait for content to load
           c. Extract job listing elements
           d. For each listing: title, company, location, url
           e. Create Job with source=JobSource.yc_jobs
           f. external_id = md5 of URL
        4. Close browser, deduplicate, return jobs
        """
        try:
            from playwright.async_api import async_playwright
        except ImportError:
            log.warning("Playwright not installed — skipping YC Jobs source")
            return []

        jobs: list[Job] = []
        seen_ids: set[str] = set()

        try:
            async with async_playwright() as p:
                browser = await p.chromium.launch(headless=True)
                page = await browser.new_page()

                for query in queries:
                    try:
                        url = f"{self.BASE_URL}?query={query.replace(' ', '+')}"
                        await page.goto(url, wait_until="networkidle", timeout=15000)
                        await page.wait_for_timeout(2000)

                        # Try to extract job cards
                        cards = await page.query_selector_all('.job-listing, [class*="JobListing"], [class*="job-card"], tr.job')

                        for card in cards:
                            try:
                                title_el = await card.query_selector('.job-title, [class*="title"], h2, a')
                                company_el = await card.query_selector('.company-name, [class*="company"], [class*="Company"]')
                                location_el = await card.query_selector('.job-location, [class*="location"], [class*="Location"]')
                                link_el = await card.query_selector('a[href*="/jobs/"], a[href*="/companies/"]')

                                title = await title_el.inner_text() if title_el else ""
                                company = await company_el.inner_text() if company_el else "Unknown"
                                loc = await location_el.inner_text() if location_el else ""
                                href = await link_el.get_attribute("href") if link_el else ""

                                if not title:
                                    continue

                                job_url = f"https://www.workatastartup.com{href}" if href and not href.startswith("http") else href
                                ext_id = hashlib.md5(job_url.encode()).hexdigest()

                                if ext_id in seen_ids:
                                    continue
                                seen_ids.add(ext_id)

                                jobs.append(Job(
                                    source=JobSource.yc_jobs,
                                    external_id=ext_id,
                                    title=title.strip(),
                                    company=company.strip(),
                                    location=loc.strip(),
                                    url=job_url,
                                    remote="remote" in loc.lower() if loc else False,
                                ))
                            except Exception as e:
                                log.debug("Failed to parse YC Jobs card: %s", e)
                                continue

                        log.info("YC Jobs: found %d cards for query '%s'", len(cards), query)

                    except Exception as e:
                        log.warning("YC Jobs: failed to fetch query '%s': %s", query, e)
                        continue

                await browser.close()

        except Exception as e:
            log.warning("YC Jobs scraper error: %s", e)

        return jobs
