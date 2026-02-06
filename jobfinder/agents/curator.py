"""Curator agent — LLM-powered job ranking and recommendation."""

import json
import logging
from datetime import date

from jobfinder.config import settings
from jobfinder.llm.client import OpenRouterClient
from jobfinder.llm.prompts import (
    CURATOR_RANKING_SYSTEM,
    CURATOR_RANKING_USER,
    CURATOR_QUERY_GEN_SYSTEM,
    CURATOR_QUERY_GEN_USER,
)
from jobfinder.storage.database import Database
from jobfinder.storage.models import Recommendation, ScoredJob, UserProfile
from jobfinder.embeddings.engine import EmbeddingEngine

log = logging.getLogger(__name__)


class CuratorAgent:
    """Uses LLM to rank candidate jobs and produce final recommendations."""

    def __init__(self, db: Database) -> None:
        self.db = db
        self.llm = OpenRouterClient(db)

    async def rank(
        self, profile: UserProfile, candidates: list[tuple[int, ScoredJob]]
    ) -> list[Recommendation]:
        """Rank candidate jobs using the LLM.

        1. Build profile_text from profile using EmbeddingEngine.profile_to_text(profile.model_dump())
        2. Build candidates_json: a list of dicts with {job_id, title, company, location,
           description (first 300 chars), salary_min, salary_max, similarity_score} for each candidate
        3. Format the CURATOR_RANKING_USER prompt with profile_text, candidates_json (as
           pretty-printed JSON string), and top_n=settings.curator_top_n
        4. Call self.llm.chat() with settings.curator_model, system=CURATOR_RANKING_SYSTEM,
           user=formatted prompt
        5. Extract JSON from response using self.llm.extract_json()
        6. Parse the JSON array into Recommendation objects
           - Each item should have: rank, job_id, rationale, concerns, intro_pitch
           - Set batch_date to today
        7. Save recommendations to DB via self.db.insert_recommendations()
        8. Return the list of Recommendations

        On LLM failure, log warning and return empty list.
        """
        profile_text = EmbeddingEngine.profile_to_text(profile.model_dump())

        candidates_data = []
        for job_id, scored_job in candidates:
            candidates_data.append({
                "job_id": job_id,
                "title": scored_job.title,
                "company": scored_job.company,
                "location": scored_job.location,
                "description": scored_job.description[:300],
                "salary_min": scored_job.salary_min,
                "salary_max": scored_job.salary_max,
                "similarity_score": round(scored_job.similarity_score, 3),
            })

        user_prompt = CURATOR_RANKING_USER.format(
            profile_text=profile_text,
            candidates_json=json.dumps(candidates_data, indent=2),
            top_n=settings.curator_top_n,
        )

        messages = [
            {"role": "system", "content": CURATOR_RANKING_SYSTEM},
            {"role": "user", "content": user_prompt},
        ]

        try:
            response = await self.llm.chat(model=settings.curator_model, messages=messages, max_tokens=4000)
            result = self.llm.extract_json(response)
        except Exception as e:
            log.warning("Curator LLM call failed: %s", e)
            return []

        # Parse into Recommendations
        if not isinstance(result, list):
            log.warning("Curator returned non-list JSON: %s", type(result))
            return []

        recommendations = []
        today = date.today()
        for item in result:
            try:
                rec = Recommendation(
                    job_id=item["job_id"],
                    rank=item["rank"],
                    rationale=item.get("rationale", ""),
                    concerns=item.get("concerns", ""),
                    intro_pitch=item.get("intro_pitch", ""),
                    batch_date=today,
                )
                recommendations.append(rec)
            except (KeyError, TypeError, ValueError) as e:
                log.warning("Failed to parse recommendation item: %s — %s", item, e)
                continue

        if recommendations:
            self.db.insert_recommendations(recommendations)
            log.info("Curator produced %d recommendations", len(recommendations))

        return recommendations

    async def generate_queries(
        self, profile: UserProfile, current_queries: list[str]
    ) -> list[str]:
        """Generate evolved search queries based on feedback.

        1. Get all feedback from DB
        2. Separate into liked (up) and disliked (down) job IDs
        3. Look up job titles for each
        4. Build prompt with profile, current queries, liked/disliked job titles
        5. Call LLM with CURATOR_QUERY_GEN prompts
        6. Parse JSON array of query strings
        7. Return new queries (or current_queries on failure)
        """
        feedback_entries = self.db.get_all_feedback()
        if not feedback_entries:
            log.info("No feedback yet, keeping current queries")
            return current_queries

        liked_titles = []
        disliked_titles = []
        for entry in feedback_entries:
            job = self.db.get_job_by_id(entry.job_id)
            if job is None:
                continue
            title_str = f"{job.title} at {job.company}"
            if entry.signal == "up":
                liked_titles.append(title_str)
            else:
                disliked_titles.append(title_str)

        profile_text = EmbeddingEngine.profile_to_text(profile.model_dump())

        user_prompt = CURATOR_QUERY_GEN_USER.format(
            profile_text=profile_text,
            current_queries=json.dumps(current_queries),
            liked_jobs=json.dumps(liked_titles) if liked_titles else "None yet",
            disliked_jobs=json.dumps(disliked_titles) if disliked_titles else "None yet",
            num_queries=len(current_queries),
        )

        messages = [
            {"role": "system", "content": CURATOR_QUERY_GEN_SYSTEM},
            {"role": "user", "content": user_prompt},
        ]

        try:
            response = await self.llm.chat(model=settings.curator_model, messages=messages)
            result = self.llm.extract_json(response)
        except Exception as e:
            log.warning("Query generation LLM call failed: %s", e)
            return current_queries

        if isinstance(result, list) and all(isinstance(q, str) for q in result):
            log.info("Generated %d evolved queries", len(result))
            return result

        log.warning("Query generation returned unexpected format")
        return current_queries
