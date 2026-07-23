"""
query_parser.py
----------------
Decomposes a free-text query into structured slots for compositional matching.

PROBLEM:
  Vanilla CLIP encodes "red shirt with blue pants" and "blue shirt with
  red pants" into very similar global vectors — it loses which color goes
  with which garment.

SOLUTION:
  Parse the query into explicit (color, garment) slots:
    "A red tie and a white shirt" → [Slot(red, tie), Slot(white, shirt)]
  Then match each slot independently against region-level embeddings.

HOW COLOR→GARMENT BINDING WORKS:
  For each garment keyword found in the query, we look for the nearest
  preceding color keyword and bind them together. This correctly handles:
    "red tie and white shirt" → red→tie, white→shirt

PRODUCTION UPGRADE:
  Replace this rule-based parser with a small LLM call (few-shot prompted
  to output JSON slots) for messier real-world queries with negation,
  relative terms ("darker"), etc.
"""

from __future__ import annotations
import re
from dataclasses import dataclass, field


# ── Vocabularies ─────────────────────────────────────────────────────

COLOR_TERMS = [
    "bright yellow", "yellow", "red", "blue", "white", "black",
    "beige", "green", "gray", "grey", "orange", "pink",
]

GARMENT_TERMS = {
    "raincoat": "raincoat",
    "blazer": "blazer",
    "button-down": "button_down",
    "button down": "button_down",
    "hoodie": "hoodie",
    "t-shirt": "t_shirt",
    "tshirt": "t_shirt",
    "shirt": "button_down",
    "dress": "formal_dress",
    "tie": "tie_and_shirt",
    "jeans": "jeans_and_tee",
}

ENV_TERMS = {
    "office": "office",
    "workplace": "office",
    "park": "park",
    "bench": "park",
    "street": "urban_street",
    "city": "urban_street",
    "urban": "urban_street",
    "home": "home",
    "indoors": "home",
}

STYLE_TERMS = {
    "formal": "formal",
    "professional": "business",
    "business": "business",
    "casual": "casual",
    "weekend": "weekend",
}


# ── Data structures ──────────────────────────────────────────────────

@dataclass
class Slot:
    """A (color, garment) pair extracted from the query."""
    color: str | None
    garment: str | None


@dataclass
class ParsedQuery:
    """Structured representation of a natural language query."""
    raw: str
    slots: list[Slot] = field(default_factory=list)
    environment: str | None = None
    style: str | None = None


# ── Parser ───────────────────────────────────────────────────────────

def parse(query: str) -> ParsedQuery:
    """
    Parse a natural language query into structured slots.

    Example:
        parse("A red tie and a white shirt in a formal setting")
        → ParsedQuery(
            slots=[Slot(red, tie_and_shirt), Slot(white, button_down)],
            environment=None,
            style="formal"
          )
    """
    q = query.lower()

    # Extract environment and style
    env = next((v for k, v in ENV_TERMS.items() if k in q), None)
    style = next((v for k, v in STYLE_TERMS.items() if k in q), None)

    # Find garment mentions with their position in the string
    garment_hits = []
    for term, canon in GARMENT_TERMS.items():
        for m in re.finditer(re.escape(term), q):
            garment_hits.append((m.start(), canon))
    garment_hits.sort()

    # Find color mentions with their position (longest first to match
    # "bright yellow" before "yellow")
    color_hits = []
    for term in sorted(COLOR_TERMS, key=len, reverse=True):
        for m in re.finditer(re.escape(term), q):
            color_hits.append((m.start(), term.replace(" ", "_")))
    color_hits.sort()

    # Bind each garment to its nearest preceding color
    slots = []
    used_colors = set()
    for pos, garment in garment_hits:
        best_color, best_dist = None, float("inf")
        for cpos, cname in color_hits:
            if cpos in used_colors:
                continue
            dist = pos - cpos  # positive = color comes before garment
            if 0 <= dist < best_dist:
                best_dist, best_color = dist, cname
                best_cpos = cpos
        if best_color:
            used_colors.add(best_cpos)
        slots.append(Slot(color=best_color, garment=garment))

    # Handle color-only mentions (no garment keyword)
    if not slots and color_hits:
        slots.append(Slot(color=color_hits[0][1], garment=None))

    return ParsedQuery(raw=query, slots=slots, environment=env, style=style)
