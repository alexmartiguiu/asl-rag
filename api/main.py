"""FastAPI app: POST /search streams a Gemini answer plus person cards.

Run:
    uv run uvicorn api.main:app --reload --port 8000
"""

from __future__ import annotations

import json
from collections.abc import Iterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from api.search import list_all_points, person_card, retrieve, stream_answer

app = FastAPI(title="asl-rag")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class SearchRequest(BaseModel):
    query: str
    k: int = Field(default=6, ge=1, le=20)


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.get("/people")
def people() -> dict:
    """Return every record in the index, with the exact text that was embedded."""
    return list_all_points()


@app.post("/search")
def search(req: SearchRequest) -> StreamingResponse:
    """Stream NDJSON events: first a `people` event, then `delta` chunks, then `done`."""
    people = retrieve(req.query, k=req.k)
    cards = [person_card(p) for p in people]

    def gen() -> Iterator[bytes]:
        yield (json.dumps({"type": "people", "people": cards}) + "\n").encode()
        for text in stream_answer(req.query, people):
            yield (json.dumps({"type": "delta", "text": text}) + "\n").encode()
        yield (json.dumps({"type": "done"}) + "\n").encode()

    return StreamingResponse(gen(), media_type="application/x-ndjson")
