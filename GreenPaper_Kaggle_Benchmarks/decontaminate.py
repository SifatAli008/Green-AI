#!/usr/bin/env python3
"""8-gram decontamination against the MedQuAD 500 holdout."""
from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict

BASE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(BASE, "kaggle_working", "scale50k_v6_out", "rag_index_50k_cleaned", "chunks_paper_50k_cleaned.jsonl")
HOLDOUT = os.path.join(BASE, "kaggle_working", "scale50k_v6_out", "medquad_test_holdout.jsonl")
OUT = os.path.join(BASE, "kaggle_working", "scale50k_v6_out", "rag_index_50k_cleaned", "chunks_paper_50k_decontam.jsonl")
EXCL = os.path.join(BASE, "kaggle_working", "scale50k_v6_out", "rag_index_50k_cleaned", "decontam_excluded.jsonl")

NGRAM = 8
MIN_CONSECUTIVE = 4  # >3 consecutive 8-grams


def words(text):
    return re.findall(r"\w+", text.lower())


def ngrams(text, n=NGRAM):
    ws = words(text)
    if len(ws) < n:
        return []
    return [tuple(ws[i:i + n]) for i in range(len(ws) - n + 1)]


def longest_consecutive_run(chunk_ngrams_list, holdout_ngrams_set_list):
    # For each holdout, find longest run of consecutive 8-grams present in holdout.
    # We check per-holdout: slide over chunk's ngram list, count consecutive hits.
    best = 0
    for hn in holdout_ngrams_set_list:
        run = 0
        for g in chunk_ngrams_list:
            if g in hn:
                run += 1
                if run > best:
                    best = run
            else:
                run = 0
    return best


def main():
    # load holdout
    holdout_texts = []
    with open(HOLDOUT, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            holdout_texts.append((r.get("id"), r.get("answer", "")))

    holdout_ngram_sets = [set(ngrams(a)) for _, a in holdout_texts]

    # inverted index: 8-gram -> list of holdout indices containing it
    inv = defaultdict(list)
    for hi, hn in enumerate(holdout_ngram_sets):
        for g in hn:
            inv[g].append(hi)

    rows = []
    with open(CORPUS, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))

    kept = []
    excluded = []
    for r in rows:
        text = r.get("text", "")
        cgrams = ngrams(text)
        if not cgrams:
            kept.append(r)
            continue
        # candidate holdouts: those sharing at least one 8-gram
        cand_holdouts = set()
        for g in cgrams:
            for hi in inv.get(g, []):
                cand_holdouts.add(hi)
        if not cand_holdouts:
            kept.append(r)
            continue
        # detailed consecutive-run check against candidate holdouts
        cand_sets = [holdout_ngram_sets[hi] for hi in cand_holdouts]
        run = longest_consecutive_run(cgrams, cand_sets)
        if run >= MIN_CONSECUTIVE:
            excluded.append({
                "chunk_id": r.get("chunk_id"),
                "stratum": r.get("stratum"),
                "source": r.get("source"),
                "reason": "decontam_8gram",
                "max_consecutive_8grams": run,
                "text_preview": text[:120],
            })
        else:
            kept.append(r)

    with open(OUT, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(EXCL, "w", encoding="utf-8") as f:
        for e in excluded:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    from collections import Counter
    print("input", len(rows), "kept", len(kept), "excluded", len(excluded))
    print("by stratum excluded:", dict(Counter(e["stratum"] for e in excluded)))


if __name__ == "__main__":
    main()
PY