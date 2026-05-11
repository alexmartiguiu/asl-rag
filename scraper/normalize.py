"""Normalize each enriched profile into a clean, structured record using Gemini.

For each person, one Gemini call (JSON-mode, structured output) produces:
  - summary: 2–4 sentence narrative bio
  - research_interests: short list of high-level areas
  - methods: techniques the person works with
  - keywords: terms that should match search queries

Inputs:  data/snapshots/<date>/people_enriched.json
Outputs: data/snapshots/<date>/people.json   (the final indexable record set)

Cache (by content hash) under data/cache/normalize/ so reruns are cheap.

Run:
    uv run python -m scraper.normalize
    uv run python -m scraper.normalize --force   # ignore cache
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

ROOT = Path(__file__).resolve().parent.parent
SNAPSHOT_DIR = ROOT / "data" / "snapshots" / date.today().isoformat()
CACHE_DIR = ROOT / "data" / "cache" / "normalize"

load_dotenv(ROOT / ".env")

MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-2.5-flash")


@dataclass
class Normalized:
    id: str
    name: str
    role: str | None = None
    affiliation: str | None = None
    category: str | None = None
    topics: list[str] = field(default_factory=list)
    profile_url: str | None = None
    image_url: str | None = None
    links: dict[str, str] = field(default_factory=dict)
    # Gemini-derived
    summary: str = ""
    research_interests: list[str] = field(default_factory=list)
    methods: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    # Raw inputs retained for traceability / re-normalization
    scholar_publications: list[str] = field(default_factory=list)


PROMPT = """You are summarizing a research lab member's profile for a semantic
search index. Read the inputs and produce ONLY a JSON object with these fields:

- summary: 2–4 sentence narrative description of who this person is and what they
  work on. Neutral, factual. If inputs are thin, say so concisely; do not invent.
- research_interests: short list (max 6) of high-level areas, e.g.
  ["agentic AI", "multimodal learning", "evaluation"]. Lowercase, no acronyms
  expanded unless ambiguous.
- methods: short list (max 6) of concrete techniques / model families they use,
  e.g. ["transformers", "time-series language models", "RLHF"]. Empty list if
  unknown.
- keywords: short list (max 12) of search-friendly terms a colleague might type
  to find this person. Include synonyms and adjacent terms.

Rules:
- Use only information given. Do not fabricate publications, affiliations, or
  collaborations.
- Prefer specificity over generic phrases ("medical time-series modeling" beats
  "AI in healthcare").
- Output JSON only.

Inputs:
{inputs}
"""


SCHEMA = types.Schema(
    type=types.Type.OBJECT,
    properties={
        "summary": types.Schema(type=types.Type.STRING),
        "research_interests": types.Schema(
            type=types.Type.ARRAY, items=types.Schema(type=types.Type.STRING)
        ),
        "methods": types.Schema(
            type=types.Type.ARRAY, items=types.Schema(type=types.Type.STRING)
        ),
        "keywords": types.Schema(
            type=types.Type.ARRAY, items=types.Schema(type=types.Type.STRING)
        ),
    },
    required=["summary", "research_interests", "methods", "keywords"],
)


def build_inputs(person: dict) -> str:
    parts = [f"Name: {person['name']}"]
    if person.get("role"):
        parts.append(f"Role: {person['role']}")
    if person.get("affiliation"):
        parts.append(f"Affiliation: {person['affiliation']}")
    if person.get("category"):
        parts.append(f"Group: {person['category']}")
    if topics := person.get("topics"):
        parts.append(f"Topic tags on lab page: {', '.join(topics)}")
    if pubs := person.get("scholar_publications"):
        parts.append("Recent Google Scholar publication titles:")
        for t in pubs:
            parts.append(f"  - {t}")
    if site := person.get("personal_site_text"):
        parts.append("Personal site excerpt:")
        parts.append(site[:2500])
    if links := person.get("links"):
        parts.append("Per-person links: " + ", ".join(f"{k}={v}" for k, v in links.items()))
    return "\n".join(parts)


def cache_key(inputs: str) -> str:
    return hashlib.sha256(inputs.encode()).hexdigest()[:16]


def call_gemini(client: genai.Client, inputs: str) -> dict:
    resp = client.models.generate_content(
        model=MODEL,
        contents=PROMPT.format(inputs=inputs),
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=SCHEMA,
            temperature=0.2,
        ),
    )
    return json.loads(resp.text)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--enriched",
        default=str(SNAPSHOT_DIR / "people_enriched.json"),
    )
    parser.add_argument("--force", action="store_true", help="ignore normalize cache")
    args = parser.parse_args()

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        sys.exit("GEMINI_API_KEY not set in .env")

    src = Path(args.enriched)
    enriched = json.loads(src.read_text())
    print(f"[normalize] {len(enriched)} people from {src}")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    client = genai.Client(api_key=api_key)
    normalized: list[Normalized] = []
    cache_hits = 0

    for i, p in enumerate(enriched, 1):
        inputs = build_inputs(p)
        key = cache_key(inputs)
        cache_path = CACHE_DIR / f"{p['id']}-{key}.json"

        if cache_path.exists() and not args.force:
            result = json.loads(cache_path.read_text())
            cache_hits += 1
            tag = "cache"
        else:
            print(f"[{i:02d}/{len(enriched)}] → gemini: {p['name']}")
            try:
                result = call_gemini(client, inputs)
                cache_path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
                tag = "gemini"
            except Exception as e:
                print(f"    [warn] gemini call failed: {e}")
                result = {"summary": "", "research_interests": [], "methods": [], "keywords": []}
                tag = "fallback"

        normalized.append(
            Normalized(
                id=p["id"],
                name=p["name"],
                role=p.get("role"),
                affiliation=p.get("affiliation"),
                category=p.get("category"),
                topics=p.get("topics", []),
                profile_url=p.get("profile_url"),
                image_url=p.get("image_url"),
                links=p.get("links", {}),
                summary=result.get("summary", ""),
                research_interests=result.get("research_interests", []),
                methods=result.get("methods", []),
                keywords=result.get("keywords", []),
                scholar_publications=p.get("scholar_publications", []),
            )
        )
        if tag == "cache":
            pass  # quiet for cache hits

    print(f"[normalize] cache hits: {cache_hits}/{len(enriched)}")
    out = SNAPSHOT_DIR / "people.json"
    out.write_text(json.dumps([asdict(n) for n in normalized], indent=2, ensure_ascii=False))
    print(f"[normalize] wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
