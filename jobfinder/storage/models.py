from __future__ import annotations
import enum
from datetime import datetime, date, timezone
from typing import Optional
from pydantic import BaseModel, Field

class JobSource(str, enum.Enum):
    adzuna = "adzuna"
    serper = "serper"
    wellfound = "wellfound"
    yc_jobs = "yc_jobs"

class Job(BaseModel):
    source: JobSource
    external_id: str
    title: str
    company: str
    location: str = ""
    url: str = ""
    description: str = ""
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    remote: bool = False
    posted_at: Optional[datetime] = None
    discovered_at: datetime = Field(default_factory=datetime.now)
    raw_data: Optional[dict] = None

class ScoredJob(Job):
    similarity_score: float = 0.0

class Recommendation(BaseModel):
    job_id: int
    rank: int
    rationale: str
    concerns: str = ""
    intro_pitch: str = ""
    batch_date: date = Field(default_factory=lambda: date.today())

class FeedbackEntry(BaseModel):
    job_id: int
    signal: str  # "up" or "down"
    created_at: datetime = Field(default_factory=datetime.now)

class ResearchReport(BaseModel):
    company: str
    report_markdown: str
    source_urls: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.now)

class UserProfile(BaseModel):
    desired_roles: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    preferred_locations: list[str] = Field(default_factory=list)
    remote_preference: str = "flexible"  # "remote_only", "hybrid", "onsite", "flexible"
    salary_minimum: Optional[float] = None
    experience_years: Optional[int] = None
    industries: list[str] = Field(default_factory=list)
    company_size_preference: str = ""  # "startup", "mid", "enterprise", ""
    negative_keywords: list[str] = Field(default_factory=list)
    custom_search_queries: list[str] = Field(default_factory=list)
