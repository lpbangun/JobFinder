"""Feedback loop with automatic profile re-embedding."""

import json
import logging

import numpy as np

from jobfinder.config import settings
from jobfinder.embeddings.engine import get_engine, EmbeddingEngine
from jobfinder.storage.database import Database
from jobfinder.storage.models import FeedbackEntry

log = logging.getLogger(__name__)

REEMBED_EVERY = 5  # Re-embed profile after every N feedback signals


class FeedbackLoop:
    """Records feedback and adaptively updates profile embedding."""

    def __init__(self, db: Database) -> None:
        self.db = db
        self.engine = get_engine()

    def record_feedback(self, job_id: int, signal: str) -> None:
        """Record a feedback signal and maybe trigger re-embedding.

        1. Validate signal is "up" or "down"
        2. Verify job_id exists in database (raise ValueError if not)
        3. Create FeedbackEntry and insert into DB
        4. Check total feedback count — if divisible by REEMBED_EVERY, trigger _reembed_profile()
        """
        if signal not in ("up", "down"):
            raise ValueError(f"Signal must be 'up' or 'down', got '{signal}'")

        job = self.db.get_job_by_id(job_id)
        if job is None:
            raise ValueError(f"Job with id {job_id} not found")

        entry = FeedbackEntry(job_id=job_id, signal=signal)
        self.db.insert_feedback(entry)

        log.info("Recorded feedback: job %d = %s", job_id, signal)

        count = self.db.get_feedback_count()
        if count % REEMBED_EVERY == 0:
            log.info("Triggering profile re-embedding after %d feedback signals", count)
            self._reembed_profile()

    def _reembed_profile(self) -> None:
        """Re-embed the profile using weighted average with liked-jobs centroid.

        Formula: new_embedding = 0.7 * original_embedding + 0.3 * liked_centroid

        Steps:
        1. Load the current profile embedding from disk (if not found, just return)
        2. Get all feedback entries
        3. Collect liked job IDs (signal == "up")
        4. If no liked jobs, skip re-embedding
        5. For each liked job, get the job from DB, convert to text, embed it
        6. Compute centroid (mean) of all liked job embeddings
        7. Compute weighted average: 0.7 * original + 0.3 * centroid
        8. Normalize the result (divide by its L2 norm)
        9. Save to profile.npy
        """
        original = self.engine.load_profile_embedding()
        if original is None:
            log.warning("No profile embedding found, skipping re-embed")
            return

        feedback = self.db.get_all_feedback()
        liked_ids = [e.job_id for e in feedback if e.signal == "up"]

        if not liked_ids:
            log.info("No liked jobs yet, skipping re-embed")
            return

        # Embed liked jobs
        liked_texts = []
        for job_id in liked_ids:
            job = self.db.get_job_by_id(job_id)
            if job is None:
                continue
            # Use same format as analyst
            desc = job.description[:500] if job.description else ""
            parts = [f"{job.title} at {job.company}"]
            if desc:
                parts.append(desc)
            if job.location:
                parts.append(f"Location: {job.location}")
            liked_texts.append(". ".join(parts))

        if not liked_texts:
            return

        liked_embeddings = self.engine.embed_texts(liked_texts)
        centroid = np.mean(liked_embeddings, axis=0)

        # Weighted average
        new_embedding = 0.7 * original + 0.3 * centroid

        # Normalize
        norm = np.linalg.norm(new_embedding)
        if norm > 0:
            new_embedding = new_embedding / norm

        np.save(str(settings.profile_embedding_path), new_embedding)
        log.info("Profile embedding updated with feedback from %d liked jobs", len(liked_texts))

    def extract_keywords(self) -> tuple[list[str], list[str]]:
        """Extract positive and negative keyword patterns from feedback history.

        Returns (positive_keywords, negative_keywords).

        Simple heuristic:
        - For liked jobs: collect words from titles that appear 2+ times
        - For disliked jobs: collect words from titles that appear 2+ times
        - Filter out common stop words
        """
        feedback = self.db.get_all_feedback()

        stop_words = {"the", "a", "an", "and", "or", "at", "in", "for", "to", "of",
                       "is", "with", "on", "by", "as", "it", "from", "that", "this",
                       "be", "are", "was", "were", "been", "we", "our", "you", "your",
                       "-", "|", "&"}

        liked_words: dict[str, int] = {}
        disliked_words: dict[str, int] = {}

        for entry in feedback:
            job = self.db.get_job_by_id(entry.job_id)
            if job is None:
                continue
            words = job.title.lower().split()
            target = liked_words if entry.signal == "up" else disliked_words
            for word in words:
                word = word.strip(".,;:!?()[]{}\"'")
                if word and word not in stop_words and len(word) > 2:
                    target[word] = target.get(word, 0) + 1

        positive = [w for w, c in liked_words.items() if c >= 2]
        negative = [w for w, c in disliked_words.items() if c >= 2]

        return positive, negative
