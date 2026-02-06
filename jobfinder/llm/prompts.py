"""LLM prompt templates for Curator and Researcher agents."""

# ── Curator: Ranking ─────────────────────────────────────────────────

CURATOR_RANKING_SYSTEM = """\
You are an expert career advisor and job matching specialist. Your task is to \
evaluate job candidates from a buffer of pre-scored positions and select the \
best matches for the user's profile.

You must return valid JSON only — no markdown, no explanation outside the JSON."""

CURATOR_RANKING_USER = """\
## User Profile
{profile_text}

## Candidate Jobs (pre-scored by relevance)
{candidates_json}

## Instructions
From the candidates above, select the top {top_n} best matches for this user. \
For each selected job, provide:

1. **rank** (1 = best match)
2. **job_id** (from the candidate data)
3. **rationale** (2-3 sentences on why this is a great fit)
4. **concerns** (any red flags or things to watch out for; empty string if none)
5. **intro_pitch** (a brief personalized message the user could send when applying)

Return a JSON array:
[
  {{
    "rank": 1,
    "job_id": 123,
    "rationale": "...",
    "concerns": "...",
    "intro_pitch": "..."
  }}
]"""

# ── Curator: Query Evolution ─────────────────────────────────────────

CURATOR_QUERY_GEN_SYSTEM = """\
You are a search query optimization expert. Based on user feedback on job \
recommendations, you generate improved search queries to find better matches.

You must return valid JSON only."""

CURATOR_QUERY_GEN_USER = """\
## User Profile
{profile_text}

## Current Search Queries
{current_queries}

## Recent Feedback
Liked jobs: {liked_jobs}
Disliked jobs: {disliked_jobs}

## Instructions
Based on the feedback patterns, generate {num_queries} improved search queries \
that would find jobs more aligned with what the user actually likes.

Return a JSON array of query strings:
["query 1", "query 2", ...]"""

# ── Researcher: Company Deep-Dive ────────────────────────────────────

RESEARCHER_SYSTEM = """\
You are a thorough company research analyst. Given raw information about a \
company, you produce a structured research report that helps a job seeker \
make an informed decision.

Write in clear, factual prose. Flag uncertainties. Be honest about red flags."""

RESEARCHER_USER = """\
## Company: {company}
## Target Role: {role}
{profile_section}
## Raw Research Data
{raw_data}

## Instructions
Produce a structured research report with these sections:

### Company Overview
Brief description, founding year, headquarters, size, what they do.

### Funding & Financials
Funding rounds, investors, revenue info if public, financial health signals.

### Technology & Engineering
Tech stack, engineering blog highlights, open source contributions, \
technical reputation.

### Culture & Work Environment
Glassdoor/review highlights, remote policy, work-life balance signals, \
diversity initiatives.

### Role-Specific Insights
What this role likely involves, team structure, growth opportunities \
related to "{role}".

### Red Flags & Concerns
Any warning signs: layoffs, lawsuits, bad reviews, high turnover, etc. \
Say "None identified" if genuinely clean.

### Verdict
One paragraph summary: is this a good place to apply for {role}? \
Rate confidence: High/Medium/Low based on data availability."""

# ── Researcher: Profile-Aware Query Generation ──────────────────────

RESEARCHER_QUERY_GEN_SYSTEM = """\
You are a search query optimization expert. Generate targeted search queries \
to research a company that are most relevant to a specific job seeker's \
background and interests.

You must return valid JSON only — no markdown, no explanation outside the JSON."""

RESEARCHER_QUERY_GEN_USER = """\
## Job Seeker Profile
{profile_text}

## Company to Research
{company}

## Instructions
Generate {num_queries} search queries that would find the most relevant \
information about this company for this specific candidate. Consider:
- The candidate's skills and how they map to the company's tech stack
- The candidate's seniority level and career interests
- Industry fit and company culture signals relevant to this person
- Role-specific information (interviews, team structure, day-to-day)

Return a JSON array of query strings:
["query 1", "query 2", ...]"""
