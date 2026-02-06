"""SQLite database manager for JobFinder."""

from __future__ import annotations

import contextlib
import json
import logging
import sqlite3
from datetime import date, datetime
from pathlib import Path

from jobfinder.storage.models import FeedbackEntry, Job, Recommendation, ScoredJob

log = logging.getLogger(__name__)

_SCHEMA_SQL = """\
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,
    external_id TEXT NOT NULL,
    title TEXT NOT NULL,
    company TEXT NOT NULL,
    location TEXT DEFAULT '',
    url TEXT DEFAULT '',
    description TEXT DEFAULT '',
    salary_min REAL,
    salary_max REAL,
    remote INTEGER DEFAULT 0,
    posted_at TEXT,
    discovered_at TEXT NOT NULL,
    raw_data TEXT,
    UNIQUE(source, external_id)
);

CREATE TABLE IF NOT EXISTS candidate_buffer (
    job_id INTEGER PRIMARY KEY REFERENCES jobs(id),
    similarity_score REAL NOT NULL,
    batch_date TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS recommendations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id INTEGER REFERENCES jobs(id),
    rank INTEGER NOT NULL,
    rationale TEXT NOT NULL,
    concerns TEXT DEFAULT '',
    intro_pitch TEXT DEFAULT '',
    batch_date TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id INTEGER REFERENCES jobs(id),
    signal TEXT NOT NULL CHECK(signal IN ('up', 'down')),
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS research_reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    company TEXT NOT NULL,
    report_markdown TEXT NOT NULL,
    source_urls TEXT DEFAULT '[]',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS company_watchlist (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    company TEXT NOT NULL UNIQUE,
    added_at TEXT NOT NULL,
    last_researched_at TEXT
);

CREATE TABLE IF NOT EXISTS llm_costs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model TEXT NOT NULL,
    prompt_tokens INTEGER DEFAULT 0,
    completion_tokens INTEGER DEFAULT 0,
    cost_usd REAL DEFAULT 0.0,
    created_at TEXT NOT NULL
);
"""


class Database:
    """Manages all SQLite operations for the JobFinder application."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextlib.contextmanager
    def _connect(self):
        """Context manager that provides a transactional SQLite connection."""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        """Create all tables defined in the schema."""
        with self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)

    # ------------------------------------------------------------------
    # Jobs
    # ------------------------------------------------------------------

    def insert_jobs(self, jobs: list[Job]) -> int:
        """Insert jobs, ignoring duplicates. Returns count of newly inserted rows."""
        inserted = 0
        with self._connect() as conn:
            for job in jobs:
                cursor = conn.execute(
                    """INSERT OR IGNORE INTO jobs
                       (source, external_id, title, company, location, url,
                        description, salary_min, salary_max, remote,
                        posted_at, discovered_at, raw_data)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        job.source.value,
                        job.external_id,
                        job.title,
                        job.company,
                        job.location,
                        job.url,
                        job.description,
                        job.salary_min,
                        job.salary_max,
                        int(job.remote),
                        job.posted_at.isoformat() if job.posted_at else None,
                        job.discovered_at.isoformat(),
                        json.dumps(job.raw_data) if job.raw_data is not None else None,
                    ),
                )
                inserted += cursor.rowcount
        log.info("Inserted %d new jobs (out of %d provided)", inserted, len(jobs))
        return inserted

    def get_unscored_jobs(self) -> list[tuple[int, Job]]:
        """Return jobs that do not yet have a candidate_buffer entry."""
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT j.*
                   FROM jobs j
                   LEFT JOIN candidate_buffer cb ON j.id = cb.job_id
                   WHERE cb.job_id IS NULL"""
            ).fetchall()
        return [(_row_to_id(row), _row_to_job(row)) for row in rows]

    def get_job_by_id(self, job_id: int) -> Job | None:
        """Return a single Job by its database id, or None."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE id = ?", (job_id,)
            ).fetchone()
        if row is None:
            return None
        return _row_to_job(row)

    def get_job_count(self) -> int:
        """Return total number of jobs."""
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM jobs").fetchone()
        return row["cnt"]

    def get_source_counts(self) -> dict[str, int]:
        """Return a mapping of source -> job count."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT source, COUNT(*) AS cnt FROM jobs GROUP BY source"
            ).fetchall()
        return {row["source"]: row["cnt"] for row in rows}

    # ------------------------------------------------------------------
    # Candidate buffer
    # ------------------------------------------------------------------

    def upsert_buffer(self, entries: list[tuple[int, float, str]]) -> None:
        """Insert or replace candidate_buffer entries.

        Each entry is (job_id, similarity_score, batch_date_str).
        """
        with self._connect() as conn:
            conn.executemany(
                """INSERT OR REPLACE INTO candidate_buffer
                   (job_id, similarity_score, batch_date)
                   VALUES (?, ?, ?)""",
                entries,
            )
        log.info("Upserted %d candidate buffer entries", len(entries))

    def get_buffer(
        self, batch_date: str | None = None
    ) -> list[tuple[int, ScoredJob]]:
        """Return buffer entries joined with job data, ordered by score DESC."""
        with self._connect() as conn:
            if batch_date is not None:
                rows = conn.execute(
                    """SELECT j.*, cb.similarity_score
                       FROM jobs j
                       JOIN candidate_buffer cb ON j.id = cb.job_id
                       WHERE cb.batch_date = ?
                       ORDER BY cb.similarity_score DESC""",
                    (batch_date,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """SELECT j.*, cb.similarity_score
                       FROM jobs j
                       JOIN candidate_buffer cb ON j.id = cb.job_id
                       ORDER BY cb.similarity_score DESC"""
                ).fetchall()
        return [(_row_to_id(row), _row_to_scored_job(row)) for row in rows]

    # ------------------------------------------------------------------
    # Recommendations
    # ------------------------------------------------------------------

    def insert_recommendations(self, recs: list[Recommendation]) -> None:
        """Insert recommendation entries."""
        with self._connect() as conn:
            conn.executemany(
                """INSERT INTO recommendations
                   (job_id, rank, rationale, concerns, intro_pitch, batch_date)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                [
                    (
                        rec.job_id,
                        rec.rank,
                        rec.rationale,
                        rec.concerns,
                        rec.intro_pitch,
                        rec.batch_date.isoformat(),
                    )
                    for rec in recs
                ],
            )
        log.info("Inserted %d recommendations", len(recs))

    def get_today_recommendations(self) -> list[tuple[Recommendation, Job]]:
        """Return today's recommendations joined with job data, ordered by rank."""
        today_str = date.today().isoformat()
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT r.id AS rec_id, r.job_id, r.rank, r.rationale,
                          r.concerns, r.intro_pitch, r.batch_date,
                          j.source, j.external_id, j.title, j.company,
                          j.location, j.url, j.description,
                          j.salary_min, j.salary_max, j.remote,
                          j.posted_at, j.discovered_at, j.raw_data
                   FROM recommendations r
                   JOIN jobs j ON r.job_id = j.id
                   WHERE r.batch_date = ?
                   ORDER BY r.rank""",
                (today_str,),
            ).fetchall()
        results: list[tuple[Recommendation, Job]] = []
        for row in rows:
            rec = Recommendation(
                job_id=row["job_id"],
                rank=row["rank"],
                rationale=row["rationale"],
                concerns=row["concerns"] or "",
                intro_pitch=row["intro_pitch"] or "",
                batch_date=date.fromisoformat(row["batch_date"]),
            )
            job = _row_to_job_from_prefixed(row)
            results.append((rec, job))
        return results

    # ------------------------------------------------------------------
    # Feedback
    # ------------------------------------------------------------------

    def insert_feedback(self, entry: FeedbackEntry) -> None:
        """Insert a feedback entry."""
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO feedback (job_id, signal, created_at)
                   VALUES (?, ?, ?)""",
                (entry.job_id, entry.signal, entry.created_at.isoformat()),
            )
        log.info("Inserted feedback for job %d: %s", entry.job_id, entry.signal)

    def get_all_feedback(self) -> list[FeedbackEntry]:
        """Return all feedback entries ordered by created_at."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM feedback ORDER BY created_at"
            ).fetchall()
        return [
            FeedbackEntry(
                job_id=row["job_id"],
                signal=row["signal"],
                created_at=datetime.fromisoformat(row["created_at"]),
            )
            for row in rows
        ]

    def get_feedback_count(self) -> int:
        """Return total number of feedback entries."""
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM feedback").fetchone()
        return row["cnt"]

    # ------------------------------------------------------------------
    # LLM costs
    # ------------------------------------------------------------------

    def log_llm_cost(
        self,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float,
    ) -> None:
        """Record an LLM usage cost entry."""
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO llm_costs
                   (model, prompt_tokens, completion_tokens, cost_usd, created_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (
                    model,
                    prompt_tokens,
                    completion_tokens,
                    cost_usd,
                    datetime.now(tz=None).isoformat(),
                ),
            )

    def get_total_cost(self) -> float:
        """Return the total LLM cost in USD."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT SUM(cost_usd) AS total FROM llm_costs"
            ).fetchone()
        return row["total"] or 0.0

    # ------------------------------------------------------------------
    # Watchlist
    # ------------------------------------------------------------------

    def add_to_watchlist(self, company: str) -> None:
        """Add a company to the watchlist."""
        with self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO company_watchlist (company, added_at) VALUES (?, ?)",
                (company, datetime.utcnow().isoformat()),
            )

    def get_watchlist(self) -> list[dict]:
        """Return all watchlist entries."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT company, added_at, last_researched_at FROM company_watchlist ORDER BY added_at"
            ).fetchall()
        return [dict(row) for row in rows]

    def get_watchlist_due_for_research(self, interval_days: int) -> list[str]:
        """Return company names from watchlist that need research.

        A company is due when last_researched_at is NULL or older than
        *interval_days* days ago.
        """
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT company FROM company_watchlist
                   WHERE last_researched_at IS NULL
                      OR last_researched_at <= datetime('now', ?)
                   ORDER BY added_at""",
                (f"-{interval_days} days",),
            ).fetchall()
        return [row["company"] for row in rows]

    def update_watchlist_researched(self, company: str) -> None:
        """Set last_researched_at to now for the given company."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE company_watchlist SET last_researched_at = ? WHERE company = ?",
                (datetime.now(tz=None).isoformat(), company),
            )

    def get_frequent_companies(self, min_count: int = 3) -> list[tuple[str, int]]:
        """Return companies appearing in min_count or more jobs."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT company, COUNT(*) as cnt FROM jobs GROUP BY company HAVING cnt >= ? ORDER BY cnt DESC",
                (min_count,),
            ).fetchall()
        return [(row["company"], row["cnt"]) for row in rows]

    def get_cost_breakdown(self) -> list[dict]:
        """Return LLM cost breakdown by model."""
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT model, COUNT(*) as calls, SUM(prompt_tokens) as total_prompt,
                   SUM(completion_tokens) as total_completion, SUM(cost_usd) as total_cost
                   FROM llm_costs GROUP BY model ORDER BY total_cost DESC"""
            ).fetchall()
        return [dict(row) for row in rows]

    def get_last_run_time(self) -> str | None:
        """Return the most recent job discovered_at timestamp."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT MAX(discovered_at) as last_run FROM jobs"
            ).fetchone()
        return row["last_run"] if row else None

    def get_digest_stats(self) -> dict:
        """Return weekly digest stats."""
        with self._connect() as conn:
            jobs_week = conn.execute(
                "SELECT COUNT(*) as cnt FROM jobs WHERE discovered_at >= date('now', '-7 days')"
            ).fetchone()["cnt"]
            recs_week = conn.execute(
                "SELECT COUNT(*) as cnt FROM recommendations WHERE batch_date >= date('now', '-7 days')"
            ).fetchone()["cnt"]
            feedback_week = conn.execute(
                "SELECT COUNT(*) as cnt FROM feedback WHERE created_at >= date('now', '-7 days')"
            ).fetchone()["cnt"]
        return {
            "jobs_this_week": jobs_week,
            "recommendations_this_week": recs_week,
            "feedback_this_week": feedback_week,
            "total_cost": self.get_total_cost(),
        }


# ======================================================================
# Private helpers for row -> model conversion
# ======================================================================


def _row_to_id(row: sqlite3.Row) -> int:
    """Extract the job id from a row."""
    return row["id"]


def _row_to_job(row: sqlite3.Row) -> Job:
    """Convert a sqlite3.Row from the jobs table into a Job model."""
    raw = row["raw_data"]
    return Job(
        source=row["source"],
        external_id=row["external_id"],
        title=row["title"],
        company=row["company"],
        location=row["location"] or "",
        url=row["url"] or "",
        description=row["description"] or "",
        salary_min=row["salary_min"],
        salary_max=row["salary_max"],
        remote=bool(row["remote"]),
        posted_at=datetime.fromisoformat(row["posted_at"]) if row["posted_at"] else None,
        discovered_at=datetime.fromisoformat(row["discovered_at"]),
        raw_data=json.loads(raw) if raw else None,
    )


def _row_to_scored_job(row: sqlite3.Row) -> ScoredJob:
    """Convert a sqlite3.Row (jobs JOIN candidate_buffer) into a ScoredJob."""
    raw = row["raw_data"]
    return ScoredJob(
        source=row["source"],
        external_id=row["external_id"],
        title=row["title"],
        company=row["company"],
        location=row["location"] or "",
        url=row["url"] or "",
        description=row["description"] or "",
        salary_min=row["salary_min"],
        salary_max=row["salary_max"],
        remote=bool(row["remote"]),
        posted_at=datetime.fromisoformat(row["posted_at"]) if row["posted_at"] else None,
        discovered_at=datetime.fromisoformat(row["discovered_at"]),
        raw_data=json.loads(raw) if raw else None,
        similarity_score=row["similarity_score"],
    )


def _row_to_job_from_prefixed(row: sqlite3.Row) -> Job:
    """Convert a joined row that contains job columns by name into a Job."""
    raw = row["raw_data"]
    return Job(
        source=row["source"],
        external_id=row["external_id"],
        title=row["title"],
        company=row["company"],
        location=row["location"] or "",
        url=row["url"] or "",
        description=row["description"] or "",
        salary_min=row["salary_min"],
        salary_max=row["salary_max"],
        remote=bool(row["remote"]),
        posted_at=datetime.fromisoformat(row["posted_at"]) if row["posted_at"] else None,
        discovered_at=datetime.fromisoformat(row["discovered_at"]),
        raw_data=json.loads(raw) if raw else None,
    )
