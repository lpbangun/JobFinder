"""Analyst agent — scores jobs using local embeddings."""

import json
import logging
from datetime import date

import numpy as np

from jobfinder.config import settings
from jobfinder.embeddings.engine import EmbeddingEngine, get_engine
from jobfinder.storage.database import Database
from jobfinder.storage.models import Job, UserProfile

log = logging.getLogger(__name__)


class AnalystAgent:
    """Scores unscored jobs against the user's profile embedding."""

    def __init__(self, db: Database) -> None:
        self.db = db
        self.engine: EmbeddingEngine = get_engine()

    def _load_or_build_profile_embedding(self) -> np.ndarray:
        """Load existing profile embedding or build a new one.

        1. Try to load from data/profile.npy
        2. If not found, load profile.json, convert to text via profile_to_text(),
           then build and save embedding
        3. Raise FileNotFoundError if profile.json doesn't exist either
        """
        embedding = self.engine.load_profile_embedding()
        if embedding is not None:
            log.info("Loaded existing profile embedding")
            return embedding

        # Build from profile.json
        if not settings.profile_path.exists():
            raise FileNotFoundError(
                f"Profile not found at {settings.profile_path}. "
                "Run 'jobfinder profile setup' first."
            )

        profile_data = json.loads(settings.profile_path.read_text(encoding="utf-8"))
        profile_text = EmbeddingEngine.profile_to_text(profile_data)
        log.info("Building profile embedding from profile text")
        return self.engine.build_profile_embedding(profile_text)

    @staticmethod
    def _job_to_text(job: Job) -> str:
        """Convert a job to text suitable for embedding.

        Combines: title + " at " + company + ". " + description[:500] + " Location: " + location
        """
        desc = job.description[:500] if job.description else ""
        parts = [f"{job.title} at {job.company}"]
        if desc:
            parts.append(desc)
        if job.location:
            parts.append(f"Location: {job.location}")
        return ". ".join(parts)

    def _apply_hard_filters(self, job: Job, profile: UserProfile) -> bool:
        """Apply hard filters that disqualify a job regardless of similarity.

        Returns True if the job PASSES (should be kept).

        Filters:
        1. Salary filter: if profile.salary_minimum is set and job.salary_max is set,
           reject if salary_max < salary_minimum
        2. Negative keywords: if any negative keyword appears in the job title or
           description (case-insensitive), reject
        """
        # Salary filter
        if profile.salary_minimum and job.salary_max:
            if job.salary_max < profile.salary_minimum:
                return False

        # Negative keyword filter
        if profile.negative_keywords:
            text = f"{job.title} {job.description}".lower()
            for keyword in profile.negative_keywords:
                if keyword.lower() in text:
                    return False

        return True

    async def run(self) -> int:
        """Score all unscored jobs and populate the candidate buffer.

        Flow:
        1. Load/build profile embedding
        2. Load profile (for hard filters)
        3. Get unscored jobs from DB
        4. If no unscored jobs, log and return 0
        5. Convert all jobs to text using _job_to_text
        6. Batch embed all job texts
        7. Compute batch cosine similarity against profile embedding
        8. Load profile for hard filters
        9. For each job:
           - Check hard filters (salary, negative keywords)
           - If passes AND similarity >= settings.similarity_threshold, add to buffer
        10. Sort by similarity descending, take top settings.analyst_buffer_size
        11. Upsert to candidate_buffer with today's date
        12. Log summary and return count of buffered jobs
        """
        profile_embedding = self._load_or_build_profile_embedding()

        # Load profile for hard filters
        profile_data = json.loads(settings.profile_path.read_text(encoding="utf-8"))
        profile = UserProfile(**profile_data)

        # Get unscored jobs
        unscored = self.db.get_unscored_jobs()
        if not unscored:
            log.info("No unscored jobs to analyze")
            return 0

        log.info("Analyzing %d unscored jobs", len(unscored))

        # Prepare texts and embed
        job_ids = [jid for jid, _ in unscored]
        jobs = [job for _, job in unscored]
        texts = [self._job_to_text(job) for job in jobs]

        job_embeddings = self.engine.embed_texts(texts)
        similarities = self.engine.batch_cosine_similarity(profile_embedding, job_embeddings)

        # Filter and score
        candidates = []
        for i, (job_id, job) in enumerate(zip(job_ids, jobs)):
            score = float(similarities[i])

            if not self._apply_hard_filters(job, profile):
                continue

            if score >= settings.similarity_threshold:
                candidates.append((job_id, score))

        # Sort by score descending, take top N
        candidates.sort(key=lambda x: x[1], reverse=True)
        candidates = candidates[:settings.analyst_buffer_size]

        # Upsert to buffer
        today_str = date.today().isoformat()
        buffer_entries = [(jid, score, today_str) for jid, score in candidates]
        self.db.upsert_buffer(buffer_entries)

        log.info(
            "Analyst: %d/%d jobs passed filters, %d added to buffer (threshold=%.2f)",
            len(candidates), len(unscored), len(buffer_entries), settings.similarity_threshold,
        )

        return len(buffer_entries)
