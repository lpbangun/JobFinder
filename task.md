# JobFinder Implementation Checklist

## Phase 1: Foundation (Data & CLI)

- [ ] **Environment Security**
  - [ ] Create `.gitignore` (Exclude `.env`, `.venv`, DBs)
  - [ ] Initialize git repository
  - [ ] Create virtual environment (`python -m venv .venv`) and activate
- [ ] **Config & Setup**
  - [ ] Create `jobfinder/config.py` (Env loading, constants)
  - [ ] Create `jobfinder/storage/database.py` (SQLite setup, WAL mode)
  - [ ] Create `jobfinder/storage/models.py` (Pydantic models)
  - [ ] Create `pyproject.toml` (Dependencies)
- [ ] **Data Sources (Scout Layer)**
  - [ ] Implement `jobfinder/sources/adzuna.py` (Basic API fetch)
  - [ ] Implement `jobfinder/sources/serper.py` (Google Jobs search)
  - [ ] Implement `jobfinder/agents/scout.py` (Harvest logic, dedup, DB insertion)
- [ ] **Basic CLI**
  - [ ] Implement `jobfinder/cli.py` (Entry point, `run`, `today` commands)
  - [ ] Implement `jobfinder/display/renderer.py` (Rich output formatting)

## Phase 2: Intelligence (AI & Ranking)

- [ ] **Embeddings Engine**
  - [ ] Implement `jobfinder/embeddings/engine.py` (sentence-transformers wrapper)
- [ ] **Analyst Agent**
  - [ ] Implement `jobfinder/agents/analyst.py` (Semantic scoring & buffering)
- [ ] **Curator Agent (LLM)**
  - [ ] Implement `jobfinder/llm/client.py` (OpenRouter unified client)
  - [ ] Implement `jobfinder/llm/prompts.py` (Prompt templates)
  - [ ] Implement `jobfinder/agents/curator.py` (Ranking & query generation)
- [ ] **Orchestration**
  - [ ] Refine `jobfinder/orchestrator.py` to connect Scout -> Analyst -> Curator

## Phase 3: Feedback & Personalization

- [ ] **Feedback Loop**
  - [ ] Implement `jobfinder/feedback/loop.py` (Signal processing, keyword extraction)
  - [ ] Add `feedback` command to CLI
- [ ] **Personalization Logic**
  - [ ] Implement profile re-embedding trigger
  - [ ] Implement query evolution feedback (Curator prompt injection)

## Phase 4: Research Module

- [ ] **Company Research**
  - [ ] Implement `jobfinder/sources/wellfound.py` & `yc_jobs.py` (Playwright)
  - [ ] Implement `jobfinder/agents/researcher.py` (Deep research via Grok/Firecrawl)
  - [ ] Add `research` command to CLI
  - [ ] Update Orchestrator to schedule research tasks (every 5 days)

## Phase 5: Polish & Production

- [ ] **Reporting & Monitoring**
  - [ ] Implement `jobfinder digest` (Weekly summary)
  - [ ] Implement `jobfinder status` (Cost/Health dashboard)
  - [ ] Implement `jobfinder watchlist` (Company tracking)
- [ ] **Refinement**
  - [ ] Add `company_watchlist` auto-detection logic
  - [ ] Hardening (Error handling, retries, logging)
  - [ ] Finalize `README.md` and installation instructions
