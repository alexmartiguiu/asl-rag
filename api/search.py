"""Search core: embed query → retrieve top-K from Qdrant → Gemini answer."""

from __future__ import annotations

import os
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from qdrant_client import QdrantClient

from api.prompts import SYSTEM_PROMPT, build_user_prompt
from indexer.embed import embed_one

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

COLLECTION = os.getenv("QDRANT_COLLECTION", "asl_people")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None
CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-2.5-flash")


@lru_cache(maxsize=1)
def _qdrant() -> QdrantClient:
    return QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)


@lru_cache(maxsize=1)
def _genai() -> genai.Client:
    return genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


def list_all_points() -> dict:
    """Dump every point in the collection — used by the Index inspector UI."""
    client = _qdrant()
    info = client.get_collection(COLLECTION)
    vectors_cfg = info.config.params.vectors
    dim = getattr(vectors_cfg, "size", None)
    distance = getattr(vectors_cfg, "distance", None)

    points: list[dict] = []
    offset = None
    while True:
        batch, offset = client.scroll(
            collection_name=COLLECTION,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        points.extend(b.payload or {} for b in batch)
        if offset is None:
            break

    points.sort(key=lambda p: p.get("name", ""))
    return {
        "collection": COLLECTION,
        "count": info.points_count,
        "dim": dim,
        "distance": str(distance),
        "points": points,
    }


def retrieve(query: str, k: int = 6) -> list[dict]:
    vec = embed_one(query, task_type="RETRIEVAL_QUERY")
    hits = _qdrant().query_points(
        collection_name=COLLECTION,
        query=vec,
        limit=k,
        with_payload=True,
    ).points
    return [{"score": h.score, **(h.payload or {})} for h in hits]


def stream_answer(query: str, people: list[dict]) -> Iterator[str]:
    user_prompt = build_user_prompt(query, people)
    cfg = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        temperature=0.3,
    )
    for chunk in _genai().models.generate_content_stream(
        model=CHAT_MODEL,
        contents=user_prompt,
        config=cfg,
    ):
        if chunk.text:
            yield chunk.text


def person_card(p: dict) -> dict:
    """Strip the Qdrant payload down to what the UI actually shows."""
    return {
        "id": p["id"],
        "name": p["name"],
        "role": p.get("role"),
        "affiliation": p.get("affiliation"),
        "category": p.get("category"),
        "topics": p.get("topics", []),
        "research_interests": p.get("research_interests", []),
        "methods": p.get("methods", []),
        "summary": p.get("summary", ""),
        "image_url": p.get("image_url"),
        "profile_url": p.get("profile_url"),
        "links": p.get("links", {}),
        "score": p.get("score"),
    }
