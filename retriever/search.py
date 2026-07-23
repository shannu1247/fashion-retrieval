"""
search.py  —  Part B: The Retriever
-------------------------------------
Ranked retrieval using a 3-signal scoring formula:

  score = w_global × cos(query, image_global)       [scene/vibe match]
        + w_region × best_region_score(per slot)     [compositional match]
        + w_attr   × metadata_bonus                  [attribute precision]

WHY 3 SIGNALS:
  - Global: Captures overall scene vibe ("office setting", "park", "casual").
    This is what vanilla CLIP does — works great for queries without
    specific garment/color requirements.

  - Region: Solves the compositionality problem. Each parsed (color, garment)
    slot is matched against region-level embeddings independently, so
    "red tie + white shirt" scores differently from "white tie + red shirt"
    because the colors are compared against SPECIFIC garment regions.

  - Attribute: Cheap precision boost using pre-computed zero-shot tags.
    If query says "office" and image is tagged "office" → bonus.

USAGE:
    # As a module:
    r = Retriever()
    results, parsed = r.search("A red tie and a white shirt", k=5)

    # Standalone (runs all 5 evaluation queries):
    python retriever/search.py
"""

from __future__ import annotations
import json
import os
import sys
import numpy as np
import faiss

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from indexer.encoders import get_encoder
from retriever.query_parser import parse


class Retriever:
    """
    Fashion image retriever with compositional attribute matching.

    Loads the pre-built FAISS index and metadata, then scores images
    using global similarity + region-level slot matching + attribute bonuses.
    """

    def __init__(self, prefer_clip=True):
        """Load encoder, FAISS indexes, and metadata from assets/."""
        self.encoder = get_encoder(prefer_clip=prefer_clip)

        # Load FAISS indexes
        self.g_index = faiss.read_index(
            os.path.join(config.ASSETS_DIR, "global.index"))
        self.r_index = faiss.read_index(
            os.path.join(config.ASSETS_DIR, "regions.index"))

        # Load region ownership mapping
        self.region_owner = np.load(
            os.path.join(config.ASSETS_DIR, "region_owner.npy"))
        with open(os.path.join(config.ASSETS_DIR, "region_names.json")) as f:
            self.region_names = json.load(f)

        # Load image metadata
        with open(os.path.join(config.ASSETS_DIR, "index_meta.jsonl")) as f:
            self.meta = [json.loads(line) for line in f]

        # Pre-load all region vectors for fast per-slot matching
        n = self.r_index.ntotal
        self._region_vecs = (
            np.stack([self.r_index.reconstruct(i) for i in range(n)])
            if n else np.zeros((0, 1), dtype="float32")
        )

        print(f"[Retriever] Loaded {len(self.meta)} images, "
              f"{self.g_index.ntotal} global + {n} region vectors")

    def search(self, query: str, k: int = 5,
               w_global: float = 0.5, w_region: float = 0.4, w_attr: float = 0.1):
        """
        Search for images matching a natural language query.

        Args:
            query:    Natural language search query
            k:        Number of top results to return
            w_global: Weight for global embedding similarity (default 0.5)
            w_region: Weight for region/slot matching (default 0.4)
            w_attr:   Weight for metadata attribute bonus (default 0.1)

        Returns:
            (results, parsed_query) where results is a list of dicts with
            path, filename, score, environment, garment, style, region_colors
        """
        parsed = parse(query)
        q_global = self.encoder.encode_text(query).astype("float32")

        n_images = len(self.meta)
        scores = np.zeros(n_images, dtype="float32")

        # ── Signal 1: Global similarity (scene/vibe) ─────────────
        D, I = self.g_index.search(q_global.reshape(1, -1), n_images)
        for rank, idx in enumerate(I[0]):
            if idx < 0:
                continue
            scores[idx] += w_global * D[0][rank]

        # ── Signal 2: Region/compositional matching ──────────────
        if parsed.slots and self._region_vecs.shape[0]:
            for slot in parsed.slots:
                slot_text = " ".join(
                    x for x in [slot.color, slot.garment] if x
                ).replace("_", " ")
                if not slot_text:
                    continue

                q_slot = self.encoder.encode_text(slot_text).astype("float32")
                sims = self._region_vecs @ q_slot

                # For each image, keep only the best-matching region
                best_per_image = {}
                for region_idx, owner in enumerate(self.region_owner):
                    s = sims[region_idx]
                    if owner not in best_per_image or s > best_per_image[owner]:
                        best_per_image[owner] = s

                for owner, s in best_per_image.items():
                    scores[owner] += (w_region / max(1, len(parsed.slots))) * s

        # ── Signal 3: Attribute metadata bonus ───────────────────
        for i, m in enumerate(self.meta):
            bonus = 0.0

            # Environment match
            if parsed.environment and m.get("environment") == parsed.environment:
                bonus += 1.0 * m.get("environment_confidence", 1.0)

            # Style match
            if parsed.style and m.get("style") == parsed.style:
                bonus += 1.0 * m.get("style_confidence", 1.0)

            # Color and garment match per slot
            region_colors = m.get("region_colors", {})
            for slot in parsed.slots:
                if slot.color and slot.color in region_colors.values():
                    bonus += 0.5
                if slot.garment and slot.garment == m.get("garment"):
                    bonus += 0.5 * m.get("garment_confidence", 1.0)

            scores[i] += w_attr * bonus

        # ── Return top-k results ─────────────────────────────────
        top_idx = np.argsort(-scores)[:k]
        results = []
        for idx in top_idx:
            m = self.meta[idx]
            results.append({
                "path":          m["path"],
                "filename":      m["filename"],
                "score":         float(scores[idx]),
                "environment":   m.get("environment"),
                "garment":       m.get("garment"),
                "style":         m.get("style"),
                "region_colors": m.get("region_colors", {}),
            })
        return results, parsed


# ── Standalone: run all 5 evaluation queries ─────────────────────────

if __name__ == "__main__":
    r = Retriever(prefer_clip=True)

    eval_queries = [
        "A person in a bright yellow raincoat.",
        "Professional business attire inside a modern office.",
        "Someone wearing a blue shirt sitting on a park bench.",
        "Casual weekend outfit for a city walk.",
        "A red tie and a white shirt in a formal setting.",
    ]

    for q in eval_queries:
        results, parsed = r.search(q, k=5)
        print(f"\nQUERY: {q}")
        print(f"  Parsed: slots={parsed.slots} env={parsed.environment} "
              f"style={parsed.style}")
        for res in results:
            print(f"    {res['filename']}  score={res['score']:.3f}  "
                  f"env={res['environment']}  garment={res['garment']}  "
                  f"colors={res['region_colors']}")
