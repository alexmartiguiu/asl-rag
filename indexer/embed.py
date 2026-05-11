"""Wrappers around Gemini's embedding API.

We use `gemini-embedding-001` at 768 dims (smaller is plenty for ~tens of
docs and stays well inside Qdrant free-tier resource budgets).
"""

from __future__ import annotations

import os
from functools import lru_cache

from google import genai
from google.genai import types

EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
EMBED_DIM = int(os.getenv("EMBED_DIM", "768"))


@lru_cache(maxsize=1)
def _client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not set in environment")
    return genai.Client(api_key=api_key)


def embed_one(text: str, *, task_type: str) -> list[float]:
    """Embed a single string.

    task_type controls Gemini's task-conditioned embedding:
      - RETRIEVAL_DOCUMENT  for stored items
      - RETRIEVAL_QUERY     for query strings
    """
    resp = _client().models.embed_content(
        model=EMBED_MODEL,
        contents=text,
        config=types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=EMBED_DIM,
        ),
    )
    return list(resp.embeddings[0].values)


def embed_batch(texts: list[str], *, task_type: str) -> list[list[float]]:
    if not texts:
        return []
    resp = _client().models.embed_content(
        model=EMBED_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=EMBED_DIM,
        ),
    )
    return [list(e.values) for e in resp.embeddings]
