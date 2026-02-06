"""Pipeline orchestrator — coordinates all agents."""

import json
import logging
from datetime import date

from jobfinder.config import settings
from jobfinder.storage.database import Database
from jobfinder.storage.models import UserProfile
from jobfinder.agents.scout import ScoutAgent
from jobfinder.agents.analyst import AnalystAgent
from jobfinder.agents.curator import CuratorAgent
from jobfinder.agents.researcher import ResearcherAgent

log = logging.getLogger(__name__)


class Pipeline:
    """Orchestrates the full JobFinder pipeline."""

    def __init__(self, db: Database | None = None) -> None:
        self.db = db or Database(settings.db_path)

    def _load_profile(self) -> UserProfile:
        """Load user profile from disk."""
        if not settings.profile_path.exists():
            raise FileNotFoundError(
                f"Profile not found at {settings.profile_path}. "
                "Run 'jobfinder profile setup' first."
            )
        data = json.loads(settings.profile_path.read_text(encoding="utf-8"))
        return UserProfile(**data)

    async def run_scout(self) -> int:
        """Run the Scout agent to discover new jobs.

        Returns the number of newly inserted jobs.
        """
        scout = ScoutAgent(self.db)
        return await scout.run()

    async def run_analyst(self) -> int:
        """Run the Analyst agent to score unscored jobs.

        Returns the number of jobs added to the candidate buffer.
        """
        analyst = AnalystAgent(self.db)
        return await analyst.run()

    async def run_curator(self, profile: UserProfile) -> int:
        """Run the Curator agent to produce final recommendations.

        Returns the number of recommendations produced.
        """
        today_str = date.today().isoformat()
        candidates = self.db.get_buffer(batch_date=today_str)
        if not candidates:
            log.info("No candidates in buffer for today, skipping curator")
            return 0

        curator = CuratorAgent(self.db)
        recs = await curator.rank(profile, candidates)
        return len(recs)

    async def run_research(self, profile: UserProfile | None = None) -> int:
        """Research watchlist companies that are due for a refresh.

        A company is due when it has never been researched or
        ``research_interval_days`` have passed since the last report.

        Returns the number of companies researched.
        """
        due = self.db.get_watchlist_due_for_research(settings.research_interval_days)
        if not due:
            log.info("No watchlist companies due for research")
            return 0

        researcher = ResearcherAgent(self.db)
        researched = 0
        for company in due:
            try:
                log.info("Auto-researching watchlist company: %s", company)
                await researcher.research_company(company, profile=profile)
                self.db.update_watchlist_researched(company)
                researched += 1
            except Exception:
                log.exception("Research failed for %s, skipping", company)

        return researched

    async def run_full(self) -> dict:
        """Run the full pipeline: scout → analyst → curator → research.

        Returns a results dict with counts from each stage.
        """
        results = {}
        profile = self._load_profile()

        # Stage 1: Scout — discover new jobs
        new_jobs = await self.run_scout()
        results["scout_new_jobs"] = new_jobs

        # Stage 2: Analyst — score and filter with embeddings
        analyst_scored = await self.run_analyst()
        results["analyst_scored"] = analyst_scored

        # Stage 3: Curator — LLM-powered ranking
        curator_recs = await self.run_curator(profile)
        results["curator_recommendations"] = curator_recs

        # Stage 4: Research — auto-research stale watchlist companies
        companies_researched = await self.run_research(profile)
        results["companies_researched"] = companies_researched

        return results
