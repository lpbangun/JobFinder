# JobFinder CLI

AI-powered job search assistant with a tiered intelligence pipeline.
JobFinder discovers jobs from multiple sources, scores them against your profile using local embeddings, then uses an LLM to rank, explain, and draft intro pitches for the best matches.

## Features

- **Multi-source discovery** — Adzuna API, Serper (Google search), Wellfound, and Y Combinator job boards
- **Local embedding scoring** — `all-MiniLM-L6-v2` runs on your CPU at zero cost to filter jobs by relevance
- **LLM-powered curation** — A cheap model via OpenRouter ranks finalists, writes rationale, flags concerns, and drafts intro pitches
- **Company research** — Deep-dive reports on any company using web search + optional Firecrawl scraping + LLM synthesis
- **Feedback loop** — Thumbs-up/down signals drift your profile embedding over time so results improve automatically
- **Watchlist & auto-research** — Track companies of interest; the pipeline auto-refreshes research on a configurable interval
- **Cost tracking** — Every LLM call is logged; `jobfinder status` shows per-model breakdowns
- **48 tests** — Comprehensive test suite covering all agents, sources, and storage

## Quick Start

```bash
# Clone and install
git clone <repo-url> && cd JobFinder
python -m venv .venv
.venv\Scripts\activate       # Windows
# source .venv/bin/activate  # macOS / Linux
pip install -e ".[dev]"

# Configure API keys
cp .env.example .env
# Edit .env with your keys (see Configuration below)

# Set up your profile
jobfinder profile setup

# Run the scout only (no LLM cost)
jobfinder run --scout-only

# Full pipeline (scout → analyst → curator → research)
jobfinder run
```

## Command Reference

| Command | Description |
|---------|-------------|
| `jobfinder run` | Run the full pipeline (scout → analyst → curator → auto-research) |
| `jobfinder run --scout-only` | Discover jobs without scoring or ranking |
| `jobfinder today` | Show today's top recommendations |
| `jobfinder status` | Dashboard with job counts, source breakdown, LLM cost per model |
| `jobfinder feedback <job_id> up\|down` | Record a thumbs-up or thumbs-down on a job |
| `jobfinder research <company>` | Generate a deep-dive company report |
| `jobfinder digest` | Weekly summary of jobs, recommendations, and costs |
| `jobfinder watchlist add <company>` | Add a company to the watchlist for auto-research |
| `jobfinder watchlist show` | Show tracked companies and auto-detected frequent ones |
| `jobfinder profile setup` | Interactive profile creation wizard |
| `jobfinder profile show` | Display the current profile |
| `jobfinder profile edit` | Show the profile JSON path for manual editing |

Add `--verbose` / `-v` before any command for debug logging.

## Configuration

### API Keys (`.env`)

Copy `.env.example` to `.env` and fill in the keys you need:

| Variable | Required | Source | Used by |
|----------|----------|--------|---------|
| `ADZUNA_APP_ID` | Recommended | [developer.adzuna.com](https://developer.adzuna.com/) | Scout (structured job API) |
| `ADZUNA_APP_KEY` | Recommended | Same as above | Scout |
| `SERPER_API_KEY` | Recommended | [serper.dev](https://serper.dev/) | Scout (Google search), Researcher |
| `OPENROUTER_API_KEY` | For full pipeline | [openrouter.ai](https://openrouter.ai/) | Curator (ranking), Researcher (synthesis) |
| `FIRECRAWL_API_KEY` | Optional | [firecrawl.dev](https://www.firecrawl.dev/) | Researcher (deep page scraping) |

### Tuning Knobs

These can be set as environment variables or edited in `jobfinder/config.py`:

| Setting | Default | Description |
|---------|---------|-------------|
| `SIMILARITY_THRESHOLD` | `0.35` | Minimum cosine similarity for a job to enter the candidate buffer |
| `ANALYST_BUFFER_SIZE` | `50` | Max jobs to keep in the daily candidate buffer |
| `CURATOR_TOP_N` | `5` | Number of final recommendations per run |
| `RESEARCH_INTERVAL_DAYS` | `5` | Days between auto-research refreshes for watchlist companies |
| `CURATOR_MODEL` | `minimax/minimax-m2.1` | OpenRouter model for ranking (cheap, JSON-capable) |
| `RESEARCHER_MODEL` | `x-ai/grok-4-1-fast` | OpenRouter model for research synthesis (capable reasoning) |
| `ADZUNA_COUNTRY` | `us` | Adzuna country code for job searches |

## Architecture

```
jobfinder run
  │
  ├── Stage 1: Scout          (Adzuna + Serper + Wellfound + YC)
  │     └── Discovers jobs, deduplicates, inserts into SQLite
  │
  ├── Stage 2: Analyst         (local MiniLM-L6-v2 embeddings)
  │     └── Scores jobs vs. profile, fills candidate buffer
  │
  ├── Stage 3: Curator         (OpenRouter LLM)
  │     └── Ranks top candidates, writes rationale & intro pitches
  │
  └── Stage 4: Researcher      (Serper + Firecrawl + OpenRouter LLM)
        └── Auto-researches watchlist companies due for refresh
```

Each stage is progressively more expensive. The Scout costs ~$0 (free API tiers), the Analyst costs $0 (local model), and the Curator/Researcher use cheap LLMs (~$0.001-0.01 per run). Aggressive filtering at each stage minimizes LLM token spend.

### Project Structure

```
jobfinder/
├── cli.py                # Typer CLI — 8 commands + profile subcommands
├── config.py             # pydantic-settings — .env loading, all knobs
├── orchestrator.py       # Pipeline coordinator — Scout→Analyst→Curator→Research
├── logging_config.py     # Logging setup with third-party silencing
├── agents/
│   ├── scout.py          # Multi-source job discovery with dedup
│   ├── analyst.py        # Embedding-based scoring and hard filters
│   ├── curator.py        # LLM ranking + query evolution
│   └── researcher.py     # Company deep-dive via search + LLM
├── sources/
│   ├── adzuna.py         # Paginated Adzuna API client with retry
│   ├── serper.py         # Serper.dev Google search with heuristic filtering
│   ├── wellfound.py      # Playwright scraper for Wellfound
│   └── yc_jobs.py        # Playwright scraper for Y Combinator jobs
├── storage/
│   ├── database.py       # SQLite with WAL mode, 7 tables, full CRUD
│   └── models.py         # 7 Pydantic models (Job, ScoredJob, etc.)
├── embeddings/
│   └── engine.py         # MiniLM-L6-v2 singleton, encode + similarity
├── llm/
│   ├── client.py         # OpenRouter client with cost tracking + retry
│   └── prompts.py        # System/user prompt pairs for Curator & Researcher
├── feedback/
│   └── loop.py           # Feedback signals, keyword extraction, re-embedding
└── display/
    └── renderer.py       # Rich-powered tables, panels, and markdown rendering
```

### Key Design Decisions

- **SQLite with WAL mode** — Zero-setup database with concurrent read/write support and automatic dedup via `UNIQUE(source, external_id)`
- **Pydantic everywhere** — All data structures are validated models; the `Job` model is the universal currency across all agents
- **Tiered intelligence** — Local embeddings for bulk filtering, cheap LLM for curation, capable LLM only for research
- **Async HTTP** — All API calls use `httpx.AsyncClient` for concurrent fetching
- **Feedback-driven drift** — Profile embedding updates with a 70/30 blend (original + liked-jobs centroid) every 5 feedback signals

For a deeper dive into architecture decisions, see [architecture_explainer.md](architecture_explainer.md).

## Development

```bash
# Install with dev dependencies
pip install -e ".[dev]"

# Install research extras (Playwright scrapers + Firecrawl)
pip install -e ".[research]"
playwright install chromium

# Run tests
pytest tests/ -v

# Run with debug logging
jobfinder -v run
```

## License

MIT
