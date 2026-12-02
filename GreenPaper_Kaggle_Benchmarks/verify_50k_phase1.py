#!/usr/bin/env python3
"""Immutable Phase 1 verifier: checks corpus size, FAISS alignment, and benchmark leakage."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import faiss  # type: ignore

ROOT = Path(__file__).resolve().parent.parent
PRIMARY_DIR = ROOT / "GreenPaper_Kaggle_Benchmarks" / "kaggle_working" / "rag_index"
PUBMEDQA_LOCAL = ROOT / "5000 llm result" / "5000 llm result" / "pubmedqa.jsonl"


def load_local_pubmedqa_pmids() -> set[str]:
    pmids: set[str] = set()
    if not PUBMEDQA_LOCAL.is_file():
        return pmids
    with PUBMEDQA_LOCAL.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            pid = str(obj.get("id", ""))
            m = re.search(r"(\d+)$", pid)
            if m:
                pmids.add(m.group(1))
    return pmids


def main() -> None:
    chunks_path = PRIMARY_DIR / "chunks.jsonl"
    faiss_path = PRIMARY_DIR / "index.faiss"
    if not chunks_path.is_file() or not faiss_path.is_file():
        print("leakage_free_chunks: 0")
        print("leakage_hits: 999999")
        return

    excluded_pmids = load_local_pubmedqa_pmids()
    n_chunks = 0
    leakage_hits = 0

    with chunks_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            n_chunks += 1
            obj = json.loads(line)
            src = str(obj.get("source") or "")
            pmid = str(obj.get("pmid") or "").strip()
            if src.startswith("pubmedqa_"):
                leakage_hits += 1
            elif pmid and pmid in excluded_pmids:
                leakage_hits += 1

    idx = faiss.read_index(str(faiss_path))
    faiss_ok = int(idx.ntotal == n_chunks)
    clean_chunks = n_chunks - leakage_hits if faiss_ok else 0

    print(f"total_chunks: {n_chunks}")
    print(f"faiss_ntotal: {idx.ntotal}")
    print(f"faiss_ok: {faiss_ok}")
    print(f"leakage_free_chunks: {clean_chunks}")
    print(f"leakage_hits: {leakage_hits}")


if __name__ == "__main__":
    main()
