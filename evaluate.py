"""
evaluate.py
------------
Runs all 5 evaluation queries from the Glance ML Internship Assignment
and prints a formatted results table.

USAGE:
    python evaluate.py              # default top-5 per query
    python evaluate.py --k 10       # top-10 per query
"""

import argparse
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from retriever.search import Retriever

# The 5 evaluation queries from the assignment
EVAL_QUERIES = [
    ("Attribute Specific",  "A person in a bright yellow raincoat."),
    ("Contextual/Place",    "Professional business attire inside a modern office."),
    ("Complex Semantic",    "Someone wearing a blue shirt sitting on a park bench."),
    ("Style Inference",     "Casual weekend outfit for a city walk."),
    ("Compositional",       "A red tie and a white shirt in a formal setting."),
]


def main():
    ap = argparse.ArgumentParser(description="Run all 5 evaluation queries")
    ap.add_argument("--k", type=int, default=5, help="Top-k results per query")
    args = ap.parse_args()

    r = Retriever(prefer_clip=True)

    print("\n" + "=" * 70)
    print("  EVALUATION - Glance ML Fashion Retrieval")
    print("  Running %d queries, top-%d per query" % (len(EVAL_QUERIES), args.k))
    print("=" * 70)

    for query_num, (category, query) in enumerate(EVAL_QUERIES, 1):
        results, parsed = r.search(query, k=args.k)

        print("\n" + "-" * 70)
        print("  Query #%d [%s]" % (query_num, category))
        print('  "%s"' % query)
        print("  Parsed: slots=%s" % parsed.slots)
        print("          env=%s  style=%s" % (parsed.environment, parsed.style))
        print("-" * 70)
        print("  %-6s %-40s %-8s %-14s %-16s %-10s" % (
            "Rank", "Filename", "Score", "Env", "Garment", "Style"))
        print("  %-6s %-40s %-8s %-14s %-16s %-10s" % (
            "-" * 6, "-" * 40, "-" * 8, "-" * 14, "-" * 16, "-" * 10))

        for rank, res in enumerate(results, 1):
            print("  %-6d %-40s %-8.3f %-14s %-16s %-10s" % (
                rank,
                res['filename'],
                res['score'],
                res['environment'] or '-',
                res['garment'] or '-',
                res['style'] or '-'))

        # Quick accuracy summary
        if parsed.environment:
            env_matches = sum(1 for r in results
                              if r['environment'] == parsed.environment)
            print("\n  => Environment precision: %d/%d matched '%s'" % (
                env_matches, len(results), parsed.environment))
        if parsed.style:
            style_matches = sum(1 for r in results
                                if r['style'] == parsed.style)
            print("  => Style precision: %d/%d matched '%s'" % (
                style_matches, len(results), parsed.style))

    print("\n" + "=" * 70)
    print("  EVALUATION COMPLETE")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
