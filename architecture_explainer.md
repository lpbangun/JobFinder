# JobFinder Architecture — Design Decisions Explained

## Pipeline Pattern (Scout → Analyst → Curator)

JobFinder uses a **three-stage pipeline** inspired by how a real recruitment team works:

1. **Scout** — Cast a wide net across multiple job sources (Adzuna API, Serper Google
   search). Like a recruiter scrolling through job boards, the Scout doesn't judge — it
   just collects everything that *might* be relevant.

2. **Analyst** — Score every job against your profile using **local embeddings**
   (sentence-transformers). This is the "first filter" that runs entirely on your machine
   with zero API costs. Jobs that pass the similarity threshold enter the **candidate
   buffer**.

3. **Curator** — The expensive but intelligent step. A cheap LLM (via OpenRouter) reads
   the top candidates and writes human-quality rationale, flags concerns, and drafts
   intro pitches. Only the best 3-5 jobs survive.

**Why this order?** Each stage is progressively more expensive. The Scout costs ~$0
(API free tiers), the Analyst costs $0 (local model), and the Curator costs ~$0.001 per
run (cheap LLM). By filtering aggressively at each stage, we minimize LLM token spend.

---

## Tiered Intelligence

Not all AI tasks need the same model:

| Task | Model | Why |
|------|-------|-----|
| Job scoring | `all-MiniLM-L6-v2` (local) | Fast, free, 384-dim embeddings |
| Curator ranking | `minimax/minimax-m2.1` (OpenRouter) | Cheap, good at structured JSON |
| Company research | `x-ai/grok-4-1-fast` (OpenRouter) | Capable reasoning for synthesis |

This "tiered" approach keeps daily costs under $0.05 while still producing high-quality
recommendations.

---

## Pydantic Models as the Backbone

Every data structure is a **Pydantic v2 model** (`jobfinder/storage/models.py`). This
gives us:

- **Automatic validation** — API responses are parsed into typed models; bad data fails
  loudly instead of silently corrupting the database.
- **Serialization** — `.model_dump()` for DB insertion, `.model_dump_json()` for
  profile storage.
- **IDE support** — Full autocomplete and type checking throughout the codebase.

The `Job` model is the universal currency — every source produces `Job` objects, every
agent consumes them.

---

## SQLite with WAL Mode

We use **SQLite** (not Postgres, not a JSON file) because:

- **Zero setup** — No database server to install or configure.
- **WAL mode** (Write-Ahead Logging) — Allows concurrent reads while writing, which
  matters when the Scout is inserting jobs while the Analyst reads them.
- **`INSERT OR IGNORE`** with `UNIQUE(source, external_id)` — Automatic deduplication.
  The same job from Adzuna won't be inserted twice.

The database lives at `data/jobs.db` and is excluded from git via `.gitignore`.

---

## Local Embeddings (sentence-transformers)

The `all-MiniLM-L6-v2` model runs **entirely on your CPU** and produces 384-dimensional
vectors. We use these for:

1. **Profile embedding** — Your skills, roles, and preferences become a single vector.
2. **Job embedding** — Each job's title + company + description becomes a vector.
3. **Cosine similarity** — Compare profile ↔ job vectors to get a 0-1 relevance score.

The profile embedding is saved to `data/profile.npy` and **drifts over time** as you
provide feedback (70% original + 30% liked-jobs centroid).

---

## Async Throughout

All HTTP calls use `httpx.AsyncClient` with `async/await`. This means:

- Multiple API calls (Adzuna pages, Serper queries) run **concurrently**.
- The CLI uses `asyncio.run()` at the top level to bridge sync Typer → async internals.
- Sources implement `async def fetch()` so new sources slot in without blocking.

---

## pydantic-settings for Configuration

`jobfinder/config.py` uses `pydantic_settings.BaseSettings` which:

- Reads from `.env` file automatically (via `python-dotenv`).
- Validates types (e.g., `similarity_threshold: float` won't accept `"abc"`).
- Provides a **module-level singleton** (`settings = Settings()`) so any module can
  `from jobfinder.config import settings`.

---

## Feedback Loop & Embedding Drift

When you say "thumbs up" or "thumbs down" on a recommendation:

1. The signal is stored in the `feedback` table.
2. After every 5 signals, the system **re-embeds your profile**:
   - Takes the original profile embedding (70% weight).
   - Computes the centroid of all "liked" job embeddings (30% weight).
   - The result is a profile that **drifts toward jobs you actually like**.

This means the system gets better over time without you editing your profile.

---

## Cost Tracking

Every LLM call logs its cost to the `llm_costs` table:

```sql
CREATE TABLE llm_costs (
    model TEXT, prompt_tokens INTEGER, completion_tokens INTEGER,
    cost_usd REAL, created_at TEXT
)
```

`jobfinder status` shows your cumulative spend. This transparency prevents surprise
bills from OpenRouter.
