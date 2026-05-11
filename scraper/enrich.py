"""Enrich the seed records by visiting each per-person profile page and
following any personal links (Scholar, GitHub, personal site).

Inputs:  data/snapshots/<date>/people_seed.json
Outputs: data/snapshots/<date>/people_enriched.json

Run:
    uv run python -m scraper.enrich
    uv run python -m scraper.enrich --no-scholar   # skip the slow / captcha-prone step
    uv run python -m scraper.enrich --limit 5      # smoke-test on a slice
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup
from playwright.sync_api import Page, sync_playwright

BASE_URL = "https://www.agenticsystemslab.org"
ROOT = Path(__file__).resolve().parent.parent
SNAPSHOT_DIR = ROOT / "data" / "snapshots" / date.today().isoformat()

# Links present on EVERY profile page (lab-wide footer / social). Treat as noise.
LAB_LINK_NEEDLES = (
    "linkedin.com/company/agentic-systems-lab",
    "x.com/ETH_agent_lab",
    "github.com/Agentic-Systems-Lab",
    "discord.gg/b3CRrppP4y",
    "agenticsystems@ethz.ch",
    "agenticsystemslab.org",
)

LINK_KIND = {
    "scholar.google": "scholar",
    "openreview.net": "openreview",
    "github.com": "github",
    "linkedin.com": "linkedin",
    "twitter.com": "twitter",
    "x.com": "twitter",
    "huggingface.co": "huggingface",
    "arxiv.org": "arxiv",
    "orcid.org": "orcid",
    "youtube.com": "youtube",
    "ethz.ch": "eth",
    "mailto:": "email",
}


@dataclass
class Enriched:
    id: str
    name: str
    category: str | None = None        # e.g. "Core Team"
    role: str | None = None
    affiliation: str | None = None
    topics: list[str] = field(default_factory=list)
    image_url: str | None = None
    profile_url: str | None = None
    links: dict[str, str] = field(default_factory=dict)
    personal_site_text: str | None = None
    scholar_publications: list[str] = field(default_factory=list)


def classify_link(href: str) -> str:
    if href.startswith("mailto:"):
        return "email"
    for needle, kind in LINK_KIND.items():
        if needle in href:
            return kind
    return "website"


def is_lab_link(href: str) -> bool:
    return any(needle in href for needle in LAB_LINK_NEEDLES)


def fetch_profile(page: Page, slug: str) -> dict:
    url = f"{BASE_URL}/team/{slug}"
    page.goto(url, wait_until="networkidle", timeout=45_000)
    page.wait_for_timeout(800)
    return {"url": url, "html": page.content()}


def parse_profile(html: str) -> dict:
    soup = BeautifulSoup(html, "lxml")
    for t in soup(["script", "style", "noscript"]):
        t.extract()
    h1 = soup.find("h1")
    if not h1:
        return {}
    section = h1.find_parent("section")

    # Category badge ("Core Team", "Researchers", "Students", "Alumni", ...)
    category = None
    if section:
        kicker = section.find("p", class_=re.compile(r"uppercase"))
        if kicker:
            category = kicker.get_text(strip=True)

    # Topic tags: <span class="inline-flex ...rounded-md ..."> inside header.
    topics: list[str] = []
    if section:
        for span in section.select("span.inline-flex"):
            txt = span.get_text(strip=True)
            if txt and txt not in topics:
                topics.append(txt)

    # Per-person outbound links: anything that isn't lab-wide, relative, or anchor.
    links: dict[str, str] = {}
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if href.startswith("#") or href.startswith("/"):
            continue
        if is_lab_link(href):
            continue
        kind = classify_link(href)
        # Keep the first link per kind to avoid duplicates from repeated layouts.
        links.setdefault(kind, href)

    return {"h1": h1.get_text(strip=True), "category": category, "topics": topics, "links": links}


def fetch_personal_site(page: Page, url: str, max_chars: int = 4_000) -> str | None:
    """Pull the main readable text from a personal site. Best-effort."""
    try:
        page.goto(url, wait_until="domcontentloaded", timeout=30_000)
        page.wait_for_timeout(600)
        html = page.content()
    except Exception as e:
        print(f"    [warn] personal site fetch failed ({url}): {e}")
        return None
    # Use readability when content is article-shaped; fall back to body text.
    try:
        from readability import Document
        doc = Document(html)
        cleaned = BeautifulSoup(doc.summary(), "lxml").get_text(" ", strip=True)
        if len(cleaned) >= 200:
            return cleaned[:max_chars]
    except Exception:
        pass
    text = BeautifulSoup(html, "lxml").get_text(" ", strip=True)
    return text[:max_chars] if text else None


def fetch_scholar(name: str, scholar_url: str | None, limit: int = 10) -> list[str]:
    """Pull recent publication titles for a person via the `scholarly` lib.

    Prefers the user_id embedded in the Scholar URL; falls back to name search.
    Free but fragile: Scholar throws captchas. Errors are swallowed.
    """
    try:
        from scholarly import scholarly
    except Exception as e:
        print(f"    [warn] scholarly not importable: {e}")
        return []
    try:
        author = None
        if scholar_url:
            m = re.search(r"user=([\w-]+)", scholar_url)
            if m:
                author = scholarly.search_author_id(m.group(1))
        if author is None:
            it = scholarly.search_author(name)
            author = next(iter(it), None)
        if author is None:
            return []
        filled = scholarly.fill(author, sections=["publications"])
        pubs = filled.get("publications", [])[:limit]
        return [p.get("bib", {}).get("title", "").strip() for p in pubs if p.get("bib", {}).get("title")]
    except Exception as e:
        print(f"    [warn] scholar lookup failed for {name}: {type(e).__name__}: {str(e)[:80]}")
        return []


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seed",
        default=str(SNAPSHOT_DIR / "people_seed.json"),
        help="path to people_seed.json (default: today's snapshot)",
    )
    parser.add_argument("--no-scholar", action="store_true", help="skip Google Scholar lookups")
    parser.add_argument("--no-personal", action="store_true", help="skip fetching personal sites")
    parser.add_argument("--limit", type=int, default=0, help="process only the first N people")
    args = parser.parse_args()

    seed_path = Path(args.seed)
    seed = json.loads(seed_path.read_text())
    if args.limit:
        seed = seed[: args.limit]
    print(f"[enrich] {len(seed)} people from {seed_path}")

    enriched: list[Enriched] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        ctx = browser.new_context(
            viewport={"width": 1440, "height": 900},
            user_agent=(
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"
            ),
        )
        page = ctx.new_page()

        for i, s in enumerate(seed, 1):
            slug = s["id"]
            name = s["name"]
            print(f"[{i:02d}/{len(seed)}] {name}  ({slug})")

            prof = fetch_profile(page, slug)
            parsed = parse_profile(prof["html"])
            links = parsed.get("links", {})

            personal = None
            if not args.no_personal and (site := links.get("website")):
                # Don't refetch huggingface/arxiv profile pages — too noisy
                if not any(d in site for d in ("arxiv.org/abs", "huggingface.co/")):
                    print(f"    → personal site: {site}")
                    personal = fetch_personal_site(page, site)

            pubs: list[str] = []
            if not args.no_scholar and (scholar := links.get("scholar")):
                print(f"    → scholar: {scholar}")
                pubs = fetch_scholar(name, scholar)
                if pubs:
                    print(f"      pulled {len(pubs)} publications")

            enriched.append(
                Enriched(
                    id=slug,
                    name=name,
                    category=parsed.get("category"),
                    role=s.get("role"),
                    affiliation=s.get("affiliation"),
                    topics=parsed.get("topics", []),
                    image_url=s.get("image_url"),
                    profile_url=s.get("profile_url") or prof["url"],
                    links=links,
                    personal_site_text=personal,
                    scholar_publications=pubs,
                )
            )

        browser.close()

    out = SNAPSHOT_DIR / "people_enriched.json"
    out.write_text(json.dumps([asdict(e) for e in enriched], indent=2, ensure_ascii=False))
    print(f"[enrich] wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
