SYSTEM_PROMPT = """You are a helpful assistant for members of the Agentic Systems
Lab (ASL) at ETH Zürich. Your job: given a colleague's question and a short list
of candidate lab members with their bios, recommend who they should reach out to
and explain why.

Rules:
- Recommend at most 3 people unless the question explicitly asks for more.
- Cite people by name. Be specific about the overlap (cite their topics,
  methods, or publications when relevant).
- If the candidates don't clearly match, say so and recommend the best
  approximate fit rather than inventing a perfect one.
- Be concise. 4–8 sentences, plain prose. No bullet lists, no headers.
- Never invent facts, links, or affiliations that aren't in the candidates.
"""


def build_user_prompt(query: str, people: list[dict]) -> str:
    blocks = []
    for i, p in enumerate(people, 1):
        bits = [f"{i}. {p['name']}"]
        if p.get("role") or p.get("affiliation"):
            bits.append(f"   role: {p.get('role') or '—'} ({p.get('affiliation') or '—'})")
        if p.get("research_interests"):
            bits.append(f"   interests: {', '.join(p['research_interests'])}")
        if p.get("methods"):
            bits.append(f"   methods: {', '.join(p['methods'])}")
        if p.get("summary"):
            bits.append(f"   summary: {p['summary']}")
        if pubs := p.get("scholar_publications"):
            bits.append("   recent papers: " + " ; ".join(pubs[:4]))
        blocks.append("\n".join(bits))

    return (
        f"Question: {query}\n\n"
        f"Candidates (ordered by similarity):\n\n"
        + "\n\n".join(blocks)
        + "\n\nWrite the recommendation now."
    )
