"""Index people.json into Qdrant.

Reads the latest snapshot, builds an embedding text per person, embeds via
Gemini, upserts into the `asl_people` collection. Idempotent — point IDs are
derived from the person's slug, so re-running overwrites in place.

Run:
    uv run python -m indexer.upsert
    uv run python -m indexer.upsert --recreate   # drop and recreate the collection
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from datetime import date
from pathlib import Path

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from indexer.embed import EMBED_DIM, embed_batch

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

COLLECTION = os.getenv("QDRANT_COLLECTION", "asl_people")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None

ID_NAMESPACE = uuid.UUID("3f3f9c52-8a1e-4f5a-9c5e-1d2bbf41b001")


def latest_snapshot() -> Path:
    snaps = sorted((ROOT / "data" / "snapshots").iterdir())
    if not snaps:
        sys.exit("no data/snapshots/* directory found — run the scraper first")
    candidate = snaps[-1] / "people.json"
    if not candidate.exists():
        sys.exit(f"{candidate} missing — run the normalizer first")
    return candidate


def build_embedding_text(p: dict) -> str:
    """Compose the text we embed for a person.

    Order matters less than completeness — semantic search will weight
    semantically rich terms regardless of position.
    """
    parts = [f"Name: {p['name']}"]
    bits = [p.get("role"), p.get("affiliation"), p.get("category")]
    parts.append("Position: " + " | ".join(b for b in bits if b))
    if p.get("topics"):
        parts.append("Topics: " + ", ".join(p["topics"]))
    if p.get("research_interests"):
        parts.append("Interests: " + ", ".join(p["research_interests"]))
    if p.get("methods"):
        parts.append("Methods: " + ", ".join(p["methods"]))
    if p.get("keywords"):
        parts.append("Keywords: " + ", ".join(p["keywords"]))
    if p.get("summary"):
        parts.append("Summary: " + p["summary"])
    if pubs := p.get("scholar_publications"):
        parts.append("Publications: " + " ; ".join(pubs))
    return "\n".join(parts)


def ensure_collection(client: QdrantClient, *, recreate: bool) -> None:
    exists = client.collection_exists(COLLECTION)
    if exists and recreate:
        client.delete_collection(COLLECTION)
        exists = False
    if not exists:
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=qm.VectorParams(size=EMBED_DIM, distance=qm.Distance.COSINE),
        )
        # Payload indexes — let us filter by role/category at query time.
        for field in ("category", "affiliation"):
            client.create_payload_index(
                collection_name=COLLECTION,
                field_name=field,
                field_schema=qm.PayloadSchemaType.KEYWORD,
            )
        print(f"[upsert] created collection '{COLLECTION}' (dim={EMBED_DIM}, cosine)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        default=None,
        help="path to people.json (default: latest snapshot)",
    )
    parser.add_argument("--recreate", action="store_true", help="drop and recreate the collection")
    parser.add_argument("--batch", type=int, default=20)
    args = parser.parse_args()

    src = Path(args.source) if args.source else latest_snapshot()
    people = json.loads(src.read_text())
    print(f"[upsert] {len(people)} people from {src.relative_to(ROOT)}")

    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
    ensure_collection(client, recreate=args.recreate)

    points: list[qm.PointStruct] = []
    embed_texts = [build_embedding_text(p) for p in people]

    print(f"[upsert] embedding {len(embed_texts)} docs via Gemini …")
    vectors: list[list[float]] = []
    for i in range(0, len(embed_texts), args.batch):
        chunk = embed_texts[i : i + args.batch]
        vectors.extend(embed_batch(chunk, task_type="RETRIEVAL_DOCUMENT"))
        print(f"  embedded {min(i+args.batch, len(embed_texts))}/{len(embed_texts)}")

    for p, text, vec in zip(people, embed_texts, vectors):
        payload = {**p, "_embedding_text": text, "_snapshot": src.parent.name}
        points.append(
            qm.PointStruct(
                id=str(uuid.uuid5(ID_NAMESPACE, p["id"])),
                vector=vec,
                payload=payload,
            )
        )

    client.upsert(collection_name=COLLECTION, points=points)
    info = client.get_collection(COLLECTION)
    print(f"[upsert] collection now has {info.points_count} points")


if __name__ == "__main__":
    main()
