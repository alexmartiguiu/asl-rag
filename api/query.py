"""CLI: ask a question and see the top-K retrieved people.

This is the smallest end-to-end thing that proves retrieval quality, before any
LLM answer-synthesis or web UI gets layered on.

Run:
    uv run python -m api.query "who works on retrieval evaluation?"
    uv run python -m api.query "people doing multimodal time series" -k 8
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from qdrant_client import QdrantClient

from indexer.embed import embed_one

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

COLLECTION = os.getenv("QDRANT_COLLECTION", "asl_people")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None


def search(query: str, k: int = 6) -> list[dict]:
    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
    vec = embed_one(query, task_type="RETRIEVAL_QUERY")
    hits = client.query_points(
        collection_name=COLLECTION,
        query=vec,
        limit=k,
        with_payload=True,
    ).points
    return [{"score": h.score, **(h.payload or {})} for h in hits]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query", nargs="+", help="natural-language query")
    parser.add_argument("-k", type=int, default=6)
    args = parser.parse_args()

    q = " ".join(args.query)
    print(f"query: {q}\n")
    results = search(q, k=args.k)
    if not results:
        print("(no results — is the collection populated?)")
        sys.exit(0)
    for i, r in enumerate(results, 1):
        print(f"[{i}] score={r['score']:.3f}  {r['name']}  ({r.get('role') or '—'})")
        if summary := r.get("summary"):
            print(f"    {summary}")
        if r.get("research_interests"):
            print(f"    interests: {', '.join(r['research_interests'])}")
        print(f"    {r.get('profile_url', '')}")
        print()


if __name__ == "__main__":
    main()
