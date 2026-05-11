# asl-rag

Semantic search over the [Agentic Systems Lab](https://www.agenticsystemslab.org/) team page. Ask "who's working on X" or "who should I reach out to about Y" and get a cited answer plus the underlying people cards.

## Stack

- **LLM / embeddings**: Gemini 2.5 Flash + `gemini-embedding-001`
- **Vector store**: Qdrant (local Docker → Qdrant Cloud free tier in prod)
- **Scraper**: Playwright (the lab site is a client-rendered Next.js SPA)
- **API**: FastAPI, managed with `uv`
- **Frontend**: Vite + React

## Layout

```
scraper/   Playwright crawler + per-person enrichment + Gemini normalization
indexer/   Embed profiles and upsert to Qdrant
api/       FastAPI /search endpoint
web/       Vite + React UI
data/      Date-stamped JSON snapshots
```

## Setup

```bash
# 1. Python env + deps
uv sync
uv run playwright install chromium    # uses cache if already present

# 2. Local vector store
docker compose up -d qdrant

# 3. Env
cp .env.example .env   # then paste your GEMINI_API_KEY
```

## Run (will be filled in as phases land)

```bash
# Scrape → data/snapshots/<date>/people.json
uv run python -m scraper.crawl_team

# Index into Qdrant
uv run python -m indexer.upsert

# Try a query from the CLI
uv run python -m api.query "who works on retrieval evaluation?"

# Serve API
uv run uvicorn api.main:app --reload

# Frontend
cd web && npm install && npm run dev
```
