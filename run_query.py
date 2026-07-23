"""
run_query.py
------------
CLI entry point for running a single natural-language query against the
built index and copying the top-k matched images into a results/ folder.

USAGE:
    python run_query.py "A person in a bright yellow raincoat."
    python run_query.py "A red tie and a white shirt in a formal setting." --k 10
    python run_query.py "..." --images-dir "C:\\path\\to\\test"
"""

import argparse
import os
import shutil
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import config
from retriever.search import Retriever


def main():
    ap = argparse.ArgumentParser(description="Search fashion images by text query")
    ap.add_argument("query", help="Natural language search query")
    ap.add_argument("--k", type=int, default=5, help="Number of results (default: 5)")
    ap.add_argument("--images-dir", default=None,
                    help="Override images directory")
    ap.add_argument("--out", default=None,
                    help="Output folder for result images (default: ./results)")
    args = ap.parse_args()

    if args.images_dir:
        os.environ["GLANCE_IMAGES_DIR"] = args.images_dir

    # Search
    r = Retriever(prefer_clip=True)
    results, parsed = r.search(args.query, k=args.k)

    # Display results
    print("\n" + "-" * 60)
    print("  Query:  %s" % args.query)
    print("  Parsed: slots=%s" % parsed.slots)
    print("          env=%s  style=%s" % (parsed.environment, parsed.style))
    print("-" * 60 + "\n")

    out_dir = args.out or config.RESULTS_DIR
    os.makedirs(out_dir, exist_ok=True)

    for rank, res in enumerate(results, 1):
        print(f"  #{rank}  {res['filename']}")
        print(f"       score={res['score']:.3f}  env={res['environment']}  "
              f"style={res['style']}  garment={res['garment']}")
        print(f"       colors={res['region_colors']}")

        dst = os.path.join(out_dir, f"{rank:02d}_{res['filename']}")
        try:
            shutil.copy(res["path"], dst)
        except Exception as e:
            print(f"       (could not copy: {e})")

    print(f"\n  Top-{len(results)} images copied to: {os.path.abspath(out_dir)}\n")


if __name__ == "__main__":
    main()
