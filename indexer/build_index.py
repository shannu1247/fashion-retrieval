"""
build_index.py  —  Part A: The Indexer
---------------------------------------
Scans a directory of fashion images and for each image:

  1. GLOBAL EMBEDDING   — Encode the whole image for scene/style matching
  2. REGION EMBEDDINGS  — Detect the person (face detection), propose
                          upper/lower garment boxes, encode each region
                          separately for compositional attribute matching
  3. ZERO-SHOT TAGGING  — Classify environment, style, garment type by
                          comparing embeddings against text prompts
  4. COLOR EXTRACTION   — Dominant color per region (HSV analysis)

Everything is stored in:
  - FAISS IndexFlatIP  → global.index (1 vector/image) + regions.index
  - Metadata           → index_meta.jsonl (tags, colors, confidence scores)

USAGE:
    python indexer/build_index.py                          # index all images
    python indexer/build_index.py --limit 100              # quick test on 100
    python indexer/build_index.py --images-dir "C:\\test"   # custom path
    python indexer/build_index.py --no-clip                # force offline encoder
"""

import json
import os
import sys
import time
import argparse
import numpy as np
import faiss

# Add project root to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from indexer.encoders import get_encoder
from indexer.attribute_extractor import propose_regions, dominant_color_name
from indexer.zero_shot_tagger import classify_environment, classify_style, classify_garment


def build(prefer_clip=True, images_dir=None, limit=None):
    """
    Build the search index from a directory of images.

    Args:
        prefer_clip:  Try to use CLIP encoder (True) or force offline (False)
        images_dir:   Path to images directory (uses config if None)
        limit:        Max number of images to index (None = all)
    """
    images_dir = images_dir or config.get_images_dir()
    os.makedirs(config.ASSETS_DIR, exist_ok=True)

    # Initialize encoder
    encoder = get_encoder(prefer_clip=prefer_clip)

    # Discover images
    paths = config.list_images(images_dir)
    if limit:
        paths = paths[:limit]
    if not paths:
        raise RuntimeError(f"No images found under: {images_dir}")

    total = len(paths)
    print("\n" + "=" * 60)
    print("  INDEXER - Processing %d images" % total)
    print("  Source:  %s" % images_dir)
    print("  Encoder: %s (dim=%d)" % (encoder.__class__.__name__, encoder.dim))
    print("=" * 60 + "\n")

    # Storage accumulators
    global_vecs = []
    region_vecs = []
    region_owner = []    # maps region row -> image row
    region_names = []    # maps region row -> region name
    meta = []

    start_time = time.time()

    for i, path in enumerate(paths):
        # ── Step 1: Global embedding ──
        try:
            g_vec = encoder.encode_image(path)
        except Exception as e:
            print("  [SKIP] Unreadable: %s (%s)" % (os.path.basename(path), e))
            continue
        row = len(global_vecs)
        global_vecs.append(g_vec)

        # ── Step 2: Region proposals + embeddings ──
        try:
            regions = propose_regions(path)
        except Exception as e:
            print("  [WARN] Region proposal failed for %s: %s" % (os.path.basename(path), e))
            regions = {"full_frame": (0, 0, 1, 1)}

        names = list(regions.keys())
        boxes = list(regions.values())
        r_vecs = encoder.encode_image_regions(path, boxes)

        for rv, rn in zip(r_vecs, names):
            region_vecs.append(rv)
            region_owner.append(row)
            region_names.append(rn)

        # ── Step 3: Zero-shot classification ──
        env_label, env_score, _   = classify_environment(encoder, g_vec)
        style_label, style_score, _ = classify_style(encoder, g_vec)
        upper_vec = r_vecs[0] if len(r_vecs) else g_vec
        garment_label, garment_score, _ = classify_garment(encoder, upper_vec)

        # ── Step 4: Per-region dominant color ──
        try:
            region_colors = {rn: dominant_color_name(path, box)
                             for rn, box in regions.items()}
        except Exception:
            region_colors = {}

        # ── Store metadata ──
        meta.append({
            "row": row,
            "filename": os.path.basename(path),
            "path": os.path.abspath(path),
            "environment": env_label,
            "environment_confidence": round(env_score, 4),
            "style": style_label,
            "style_confidence": round(style_score, 4),
            "garment": garment_label,
            "garment_confidence": round(garment_score, 4),
            "region_colors": region_colors,
        })

        # ── Progress reporting ──
        if (i + 1) % 20 == 0 or (i + 1) == total:
            elapsed = time.time() - start_time
            rate = (i + 1) / elapsed
            eta = (total - i - 1) / rate if rate > 0 else 0
            print(f"  [{i+1:>5}/{total}]  {(i+1)/total*100:5.1f}%  "
                  f"({rate:.1f} img/s, ETA {eta:.0f}s)")

    if not global_vecs:
        raise RuntimeError("No images could be encoded. Check image directory.")

    # ── Build FAISS indexes ──────────────────────────────────────────
    print(f"\nBuilding FAISS indexes...")
    global_arr = np.stack(global_vecs).astype("float32")
    dim = global_arr.shape[1]
    region_arr = (np.stack(region_vecs).astype("float32")
                  if region_vecs else np.zeros((0, dim), dtype="float32"))

    # IndexFlatIP = exact inner product (cosine sim for L2-normalized vecs)
    g_index = faiss.IndexFlatIP(dim)
    g_index.add(global_arr)

    r_index = faiss.IndexFlatIP(dim)
    if region_arr.shape[0]:
        r_index.add(region_arr)

    # ── Save everything ──────────────────────────────────────────────
    faiss.write_index(g_index, os.path.join(config.ASSETS_DIR, "global.index"))
    faiss.write_index(r_index, os.path.join(config.ASSETS_DIR, "regions.index"))
    np.save(os.path.join(config.ASSETS_DIR, "region_owner.npy"), np.array(region_owner))
    with open(os.path.join(config.ASSETS_DIR, "region_names.json"), "w") as f:
        json.dump(region_names, f)
    with open(os.path.join(config.ASSETS_DIR, "index_meta.jsonl"), "w") as f:
        for m in meta:
            f.write(json.dumps(m) + "\n")

    elapsed = time.time() - start_time
    print("\n" + "=" * 60)
    print("  INDEX BUILT SUCCESSFULLY")
    print("  Images:         %d" % len(meta))
    print("  Global vectors: %d x %dD" % (global_arr.shape[0], dim))
    print("  Region vectors: %d x %dD" % (region_arr.shape[0], dim))
    print("  Time:           %.1fs (%.1f img/s)" % (elapsed, len(meta) / elapsed))
    print("  Saved to:       %s" % os.path.abspath(config.ASSETS_DIR))
    print("=" * 60 + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build the fashion image search index")
    ap.add_argument("--images-dir", default=None,
                    help="Path to images directory (default: from .env)")
    ap.add_argument("--limit", type=int, default=None,
                    help="Max images to index (default: all)")
    ap.add_argument("--no-clip", action="store_true",
                    help="Force the offline fallback encoder (no CLIP)")
    args, _ = ap.parse_known_args()

    build(prefer_clip=not args.no_clip, images_dir=args.images_dir, limit=args.limit)
