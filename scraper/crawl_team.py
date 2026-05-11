"""Render the ASL team section and extract per-person seed records.

The "team" is not a separate page — it's a `#team` section on the homepage of
agenticsystemslab.org. The site is a client-rendered Next.js SPA, so a real
browser is required to materialize the DOM. Each card links to a per-person
detail page at /team/<slug> which we'll crawl in the enrichment phase.

Run:
    uv run python -m scraper.crawl_team
    uv run python -m scraper.crawl_team --debug          # also dumps rendered HTML
    uv run python -m scraper.crawl_team --from-cache     # skip Playwright, parse cached HTML
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from urllib.parse import urljoin

from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright

BASE_URL = "https://www.agenticsystemslab.org"
HOME_URL = f"{BASE_URL}/"
ROOT = Path(__file__).resolve().parent.parent
SNAPSHOT_DIR = ROOT / "data" / "snapshots" / date.today().isoformat()
CACHE_DIR = ROOT / "data" / "cache"
CACHED_HTML = CACHE_DIR / "team_section.html"


@dataclass
class Person:
    id: str            # slug from /team/<slug>
    name: str
    role: str | None = None       # "Founder & Co-Director", "Multimodal AI & RL"
    affiliation: str | None = None  # "POSTDOC ETH", "PhD Researcher ETH", "ETH Zurich"
    profile_url: str | None = None
    image_url: str | None = None
    links: dict[str, str] = field(default_factory=dict)


def render_team_section() -> str:
    """Render the homepage, scroll #team into view, return that section's outerHTML."""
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
        page.goto(f"{HOME_URL}#team", wait_until="networkidle", timeout=45_000)
        page.wait_for_timeout(1_500)
        page.evaluate("document.getElementById('team')?.scrollIntoView()")
        page.wait_for_timeout(1_500)
        section = page.evaluate(
            "() => document.getElementById('team')?.outerHTML ?? null"
        )
        browser.close()
        if not section:
            raise RuntimeError("could not find #team section in rendered DOM")
        return section


def parse_team_section(html: str) -> list[Person]:
    soup = BeautifulSoup(html, "lxml")
    people: dict[str, Person] = {}

    # Cards are <div class="bg-background ..."> wrapped in <a href="/team/<slug>">.
    for card in soup.select("a[href^='/team/'] div.bg-background"):
        a = card.find_parent("a")
        if not a:
            continue
        href = a.get("href", "")
        slug = href.rsplit("/", 1)[-1]
        if not slug or slug in people:
            continue

        img = card.find("img")
        h3 = card.find("h3")
        name = (h3.get_text(strip=True) if h3 else (img.get("alt") if img else "")).strip()
        if not name:
            continue

        # The two text lines below the name. Skip the heading we already used.
        chunks = [t for t in card.stripped_strings if t and t != name]
        role = chunks[0] if chunks else None
        affiliation = chunks[1] if len(chunks) > 1 else None

        image_url = img.get("src") if img else None
        if image_url and image_url.startswith("/"):
            image_url = urljoin(BASE_URL, image_url)

        people[slug] = Person(
            id=slug,
            name=name,
            role=role,
            affiliation=affiliation,
            profile_url=urljoin(BASE_URL, href),
            image_url=image_url,
        )

    return list(people.values())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug", action="store_true", help="dump rendered HTML to cache")
    parser.add_argument(
        "--from-cache",
        action="store_true",
        help="skip Playwright; parse the previously cached team section HTML",
    )
    args = parser.parse_args()

    if args.from_cache:
        if not CACHED_HTML.exists():
            raise SystemExit(f"no cached HTML at {CACHED_HTML} — run without --from-cache first")
        html = CACHED_HTML.read_text()
        print(f"[crawl_team] loaded cached HTML ({len(html):,} chars)")
    else:
        print(f"[crawl_team] rendering {HOME_URL}#team")
        html = render_team_section()
        if args.debug:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            CACHED_HTML.write_text(html)
            print(f"[crawl_team] cached → {CACHED_HTML.relative_to(ROOT)} ({len(html):,} chars)")

    people = parse_team_section(html)
    print(f"[crawl_team] extracted {len(people)} unique people")
    for p in people:
        print(f"  - {p.name:35s}  {p.role or '':30s}  {p.affiliation or ''}")

    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    out = SNAPSHOT_DIR / "people_seed.json"
    out.write_text(json.dumps([asdict(p) for p in people], indent=2, ensure_ascii=False))
    print(f"[crawl_team] wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
