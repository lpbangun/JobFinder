import json
import logging
from pathlib import Path

from jobfinder.config import settings
from jobfinder.sources.adzuna import AdzunaSource
from jobfinder.sources.serper import SerperSource
from jobfinder.storage.database import Database
from jobfinder.storage.models import UserProfile

log = logging.getLogger(__name__)


class ScoutAgent:
    """Discovers jobs from all configured sources."""

    def __init__(self, db: Database) -> None:
        self.db = db
        self.sources = [AdzunaSource(), SerperSource()]

    def load_profile(self) -> UserProfile:
        """Load user profile from data/profile.json.

        If the file doesn't exist, raise FileNotFoundError with a helpful message
        telling the user to run 'jobfinder profile setup' first.
        """
        path = settings.profile_path
        if not path.exists():
            raise FileNotFoundError(
                f"Profile not found at {path}. Run 'jobfinder profile setup' first."
            )
        data = json.loads(path.read_text(encoding="utf-8"))
        return UserProfile(**data)

    def generate_queries(self, profile: UserProfile) -> list[str]:
        """Generate search queries from the profile.

        Strategy:
        1. For each role in desired_roles, create a base query with just the role
        2. For each role, combine with top 3 skills: "{role} {skill}"
        3. Add any custom_search_queries from the profile
        4. If preferred_locations exist, we don't add them to queries (handled by location param)
        5. Return deduplicated list

        Example: roles=["Backend Engineer", "Python Developer"], skills=["Python", "FastAPI", "PostgreSQL"]
        Produces: ["Backend Engineer", "Backend Engineer Python", "Backend Engineer FastAPI",
                   "Backend Engineer PostgreSQL", "Python Developer", "Python Developer Python", ...]
        """
        queries: list[str] = []
        top_skills = profile.skills[:3]

        for role in profile.desired_roles:
            # Base query with just the role
            queries.append(role)
            # Combine role with each of the top 3 skills
            for skill in top_skills:
                queries.append(f"{role} {skill}")

        # Add any custom search queries from the profile
        for custom_query in profile.custom_search_queries:
            queries.append(custom_query)

        # Deduplicate while preserving order
        seen: set[str] = set()
        unique: list[str] = []
        for q in queries:
            normalized = q.strip()
            if normalized and normalized not in seen:
                seen.add(normalized)
                unique.append(normalized)

        return unique

    async def run(self) -> int:
        """Run the scout across all sources.

        1. Load profile
        2. Generate queries
        3. Determine location string from profile.preferred_locations (join first 2 with ", ")
        4. For each source, call source.fetch(queries, location)
           - Gather results from all sources (run them sequentially to be polite to APIs)
        5. Collect all jobs, insert into DB via self.db.insert_jobs()
        6. Log summary: total found, newly inserted, per source
        7. Return count of newly inserted jobs
        """
        profile = self.load_profile()
        queries = self.generate_queries(profile)

        if not queries:
            log.warning("No search queries generated from profile -- nothing to scout")
            return 0

        log.info("Scout starting with %d queries", len(queries))

        # Build location string from first 2 preferred locations
        location = ""
        if profile.preferred_locations:
            location = ", ".join(profile.preferred_locations[:2])

        # Fetch from each source sequentially to be polite to APIs
        all_jobs = []
        source_counts: dict[str, int] = {}

        for source in self.sources:
            try:
                jobs = await source.fetch(queries, location)
                all_jobs.extend(jobs)
                source_counts[source.name] = len(jobs)
                log.info(
                    "Source '%s' returned %d jobs",
                    source.name,
                    len(jobs),
                )
            except Exception:
                log.exception("Source '%s' failed unexpectedly", source.name)
                source_counts[source.name] = 0

        total_found = len(all_jobs)

        if total_found == 0:
            log.info("Scout found no jobs across all sources")
            return 0

        # Insert all collected jobs into the database
        newly_inserted = self.db.insert_jobs(all_jobs)

        # Log summary
        log.info(
            "Scout complete: %d total found, %d newly inserted",
            total_found,
            newly_inserted,
        )
        for name, count in source_counts.items():
            log.info("  %s: %d jobs", name, count)

        return newly_inserted
