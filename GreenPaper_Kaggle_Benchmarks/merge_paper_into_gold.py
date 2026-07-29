#!/usr/bin/env python3
"""
Rebuild unified rag_index_gold (PubMedQA + MedQA + MMLU-Med, 6000 chunks).

Preferred:
  python eval_benchmarks.py --build_gold_index kaggle_working/rag_index_gold

This wrapper calls the same builder for convenience.
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from eval_benchmarks import build_pubmedqa_gold_rag_index  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Build unified rag_index_gold (6000 chunks)")
    p.add_argument(
        "--out_dir",
        default=os.path.join(ROOT, "kaggle_working", "rag_index_gold"),
    )
    p.add_argument(
        "--pubmedqa_only",
        action="store_true",
        help="Legacy 2000-chunk PubMedQA-only index",
    )
    args = p.parse_args()
    build_pubmedqa_gold_rag_index(
        os.path.abspath(args.out_dir),
        include_mcq_gold=not args.pubmedqa_only,
    )


if __name__ == "__main__":
    main()
