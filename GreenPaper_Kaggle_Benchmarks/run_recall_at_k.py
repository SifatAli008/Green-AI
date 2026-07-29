"""
Compute PubMedQA retrieval Recall@K including 15, 25, 50 on the gold FAISS index.

H0-style reporting: MRR + Recall@k for k in DEFAULT_KS.
Uses question-only queries (no abstract leakage), prefix-match gold ids.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np

DEFAULT_KS = (1, 3, 5, 10, 15, 25, 50, 75, 100)
DEFAULT_EMBED = "sentence-transformers/all-MiniLM-L6-v2"


def _doc_matches(doc_id: str, gold: str) -> bool:
    doc_id, gold = str(doc_id), str(gold)
    return doc_id == gold or doc_id.startswith(gold + "_")


def _relevant_hit(ranked: Sequence[str], relevant_ids: Set[str]) -> bool:
    for doc in ranked:
        for gold in relevant_ids:
            if _doc_matches(str(doc), gold):
                return True
    return False


def recall_at_k(ranked: Sequence[str], relevant_ids: Set[str], k: int) -> float:
    if not relevant_ids:
        return float("nan")
    top = [str(x) for x in ranked[: max(1, int(k))] if str(x)]
    found = sum(1 for g in relevant_ids if _relevant_hit(top, {g}))
    return float(found) / float(len(relevant_ids))


def mrr(ranked: Sequence[str], relevant_ids: Set[str]) -> float:
    if not relevant_ids:
        return float("nan")
    for rank, doc_id in enumerate(ranked, start=1):
        for gold in relevant_ids:
            if _doc_matches(str(doc_id), gold):
                return 1.0 / float(rank)
    return 0.0


def load_chunks(path: Path) -> List[Dict]:
    chunks: List[Dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def load_pubmedqa_queries(n: int | None = None, split: str = "train") -> List[Tuple[str, str]]:
    """Return list of (pubid, question). Prefer local jsonl; fall back to HF datasets."""
    local_candidates = [
        Path(r"d:\Green Paper\5000 llm result\5000 llm result\pubmedqa.jsonl"),
        Path(r"d:\Green Paper\5000 slm result\5000 run result\pubmedqa.jsonl"),
    ]
    for path in local_candidates:
        if not path.is_file():
            continue
        out: List[Tuple[str, str]] = []
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                raw_id = str(row.get("id") or row.get("pubid") or "").strip()
                q = str(row.get("question") or "").strip()
                if not q:
                    continue
                pid = raw_id
                if pid.startswith("labeled_"):
                    pid = pid[len("labeled_") :]
                elif pid.startswith("pubmedqa_"):
                    pid = pid[len("pubmedqa_") :]
                if pid and q:
                    out.append((pid, q))
                if n is not None and len(out) >= n:
                    break
        if out:
            print(f"Loaded {len(out)} queries from {path}", flush=True)
            return out

    from datasets import load_dataset

    ds = load_dataset("pubmed_qa", "pqa_labeled", split=split)
    out = []
    for row in ds:
        pid = str(row.get("pubid") or row.get("id") or "").strip()
        q = str(row.get("question") or "").strip()
        if pid and q:
            out.append((pid, q))
        if n is not None and len(out) >= n:
            break
    return out


def load_queries_from_csv(csv_path: Path, n: int | None = None) -> List[Tuple[str, str]]:
    import pandas as pd

    df = pd.read_csv(csv_path)
    df = df[(df["dataset"] == "pubmedqa") & (df["config"].astype(str).str.contains("rag", case=False))]
    # Prefer unique questions; id may be empty — fall back to item_index only if needed
    out: List[Tuple[str, str]] = []
    seen = set()
    for _, row in df.iterrows():
        q = str(row.get("question") or "").strip()
        pid = str(row.get("id") or "").strip()
        if not q or q in seen:
            continue
        seen.add(q)
        out.append((pid, q))
        if n is not None and len(out) >= n:
            break
    return out


def _gold_bases(sources: Sequence[str], source_prefix: str) -> Set[str]:
    gold_bases: Set[str] = set()
    for s in sources:
        if not s.startswith(source_prefix):
            continue
        parts = s.split("_")
        if len(parts) >= 2 and parts[1].isdigit():
            gold_bases.add(f"{parts[0]}_{parts[1]}")
    return gold_bases


def _score_ranked_lists(
    queries: List[Tuple[str, str]],
    ranked_lists: List[List[str]],
    sources: Sequence[str],
    ks: Sequence[int],
    search_k: int,
    source_prefix: str,
    method: str,
) -> Dict:
    gold_bases = _gold_bases(sources, source_prefix)
    per_query: List[Dict] = []
    skipped_no_gold = 0
    for (pid, _q), ranked in zip(queries, ranked_lists):
        if not pid:
            skipped_no_gold += 1
            continue
        if f"pubmedqa_{pid}" not in gold_bases and not any(
            s.startswith(f"pubmedqa_{pid}_") for s in sources
        ):
            skipped_no_gold += 1
            continue
        rel = {f"pubmedqa_{pid}"}  # prefix match covers _long / _0 chunk suffixes
        # Binary document-level recall (0/1): any matching gold chunk in top-k.
        row: Dict = {
            "pubid": pid,
            "mrr": mrr(ranked, rel),
            "rank_list_len": len(ranked),
        }
        for k in ks:
            row[f"recall_at_{k}"] = recall_at_k(ranked, rel, k)
        hit_rank = None
        for rank, doc in enumerate(ranked, start=1):
            if _relevant_hit([doc], rel):
                hit_rank = rank
                break
        row["first_hit_rank"] = hit_rank
        per_query.append(row)

    summary: Dict = {
        "method": method,
        "n_queries_input": len(queries),
        "n_evaluable": len(per_query),
        "n_skipped_no_gold": skipped_no_gold,
        "ks": list(ks),
        "search_k": search_k,
        "means": {},
    }
    if per_query:
        summary["means"]["mrr"] = float(np.mean([r["mrr"] for r in per_query]))
        for k in ks:
            key = f"recall_at_{k}"
            summary["means"][key] = float(np.mean([r[key] for r in per_query]))
        hits = [r["first_hit_rank"] for r in per_query if r["first_hit_rank"] is not None]
        summary["means"]["hit_rate_any"] = float(len(hits) / len(per_query))
        if hits:
            summary["means"]["mean_first_hit_rank"] = float(np.mean(hits))
    return {"summary": summary, "per_query": per_query}


def evaluate_dense(
    index,
    chunks: List[Dict],
    embedder,
    queries: List[Tuple[str, str]],
    ks: Sequence[int],
    max_k: int,
    source_prefix: str = "pubmedqa_",
) -> Dict:
    sources = [str(c.get("source") or "") for c in chunks]
    search_k = min(len(chunks), max(max_k, max(ks)))
    batch_size = 64
    questions = [q for _, q in queries]
    ranked_lists: List[List[str]] = []
    for start in range(0, len(questions), batch_size):
        batch_q = questions[start : start + batch_size]
        emb = embedder.encode(
            batch_q,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype("float32")
        _d, idxs = index.search(emb, search_k)
        for i in range(len(batch_q)):
            ranked = []
            for j in idxs[i]:
                if j < 0 or j >= len(sources):
                    continue
                ranked.append(sources[int(j)])
            ranked_lists.append(ranked)
    return _score_ranked_lists(
        queries, ranked_lists, sources, ks, search_k, source_prefix, method="dense_minilm"
    )


def evaluate_bm25(
    chunks: List[Dict],
    queries: List[Tuple[str, str]],
    ks: Sequence[int],
    max_k: int,
    source_prefix: str = "pubmedqa_",
) -> Dict:
    """Lexical BM25 ranking (no PyTorch). Uses SimpleBM25 from rag_retrieval."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from rag_retrieval import SimpleBM25

    sources = [str(c.get("source") or "") for c in chunks]
    texts = [str(c.get("text") or "") for c in chunks]
    search_k = min(len(chunks), max(max_k, max(ks)))
    bm25 = SimpleBM25(texts)
    ranked_lists: List[List[str]] = []
    for _pid, q in queries:
        hits = bm25.top_n(q, search_k)
        ranked_lists.append([sources[i] for i, _sc in hits if 0 <= i < len(sources)])
    return _score_ranked_lists(
        queries, ranked_lists, sources, ks, search_k, source_prefix, method="bm25"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Recall@K including 15/25/50/75/100 on PubMedQA gold index")
    ap.add_argument(
        "--index_dir",
        default=r"d:\Green Paper\GreenPaper_Kaggle_Benchmarks\kaggle_working\rag_index_gold",
    )
    ap.add_argument("--embed_model", default=DEFAULT_EMBED)
    ap.add_argument("--ks", default="1,3,5,10,15,25,50,75,100")
    ap.add_argument("--max_k", type=int, default=100)
    ap.add_argument("--n", type=int, default=0, help="Limit queries (0=all labeled)")
    ap.add_argument("--split", default="train")
    ap.add_argument(
        "--method",
        default="auto",
        choices=["auto", "dense", "bm25"],
        help="dense=MiniLM+FAISS; bm25=lexical (no torch); auto tries dense then BM25",
    )
    ap.add_argument(
        "--out_dir",
        default=r"d:\Green Paper\recall_at_k_out",
    )
    args = ap.parse_args()

    ks = tuple(int(x) for x in args.ks.split(",") if x.strip().isdigit())
    if not ks:
        ks = DEFAULT_KS
    max_k = max(args.max_k, max(ks))

    index_dir = Path(args.index_dir)
    chunks = load_chunks(index_dir / "chunks.jsonl")
    print(f"Loaded chunks: {len(chunks)} from {index_dir}", flush=True)

    n = args.n if args.n > 0 else None
    print("Loading PubMedQA questions...", flush=True)
    queries = load_pubmedqa_queries(n=n, split=args.split)
    print(f"Queries: {len(queries)}", flush=True)

    method = args.method
    result: Dict
    if method in ("auto", "dense"):
        try:
            import faiss
            from sentence_transformers import SentenceTransformer

            index = faiss.read_index(str(index_dir / "index.faiss"))
            print(f"FAISS ntotal={index.ntotal}; loading embedder {args.embed_model}...", flush=True)
            embedder = SentenceTransformer(args.embed_model)
            print(f"Evaluating dense Recall@K for ks={list(ks)}...", flush=True)
            result = evaluate_dense(index, chunks, embedder, queries, ks=ks, max_k=max_k)
        except Exception as exc:
            if method == "dense":
                raise
            print(f"Dense MiniLM unavailable ({exc}); falling back to BM25.", flush=True)
            method = "bm25"
            result = evaluate_bm25(chunks, queries, ks=ks, max_k=max_k)
    else:
        print(f"Evaluating BM25 Recall@K for ks={list(ks)}...", flush=True)
        result = evaluate_bm25(chunks, queries, ks=ks, max_k=max_k)

    summary = result["summary"]
    print(json.dumps(summary, indent=2), flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    import csv

    means = summary.get("means", {})
    table_path = out_dir / "recall_at_k_summary.csv"
    with table_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["index", "method", "metric", "value", "n_evaluable"])
        w.writerow(
            [
                "gold",
                summary.get("method", method),
                "mrr",
                f"{means.get('mrr', float('nan')):.6f}",
                summary["n_evaluable"],
            ]
        )
        for k in ks:
            w.writerow(
                [
                    "gold",
                    summary.get("method", method),
                    f"recall_at_{k}",
                    f"{means.get(f'recall_at_{k}', float('nan')):.6f}",
                    summary["n_evaluable"],
                ]
            )
    with (out_dir / "recall_at_k_summary.json").open("w", encoding="utf-8") as f:
        json.dump({"gold": summary, "ks": list(ks)}, f, indent=2)

    pq_path = out_dir / "recall_at_k_per_query.csv"
    if result["per_query"]:
        fields = ["pubid", "mrr", "first_hit_rank", "rank_list_len"] + [f"recall_at_{k}" for k in ks]
        with pq_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            for row in result["per_query"]:
                w.writerow(row)

    print(f"Wrote {table_path}", flush=True)
    print(f"Wrote {out_dir / 'recall_at_k_summary.json'}", flush=True)

    print(f"\n=== PubMedQA gold index Recall@K ({summary.get('method', method)}) ===")
    print(f"{'Metric':<16} {'Value':>10}")
    print("-" * 28)
    print(f"{'MRR':<16} {means.get('mrr', float('nan')):>10.4f}")
    for k in ks:
        print(f"{'Recall@' + str(k):<16} {means.get(f'recall_at_{k}', float('nan')):>10.4f}")
    print(f"n_evaluable={summary['n_evaluable']} / input={summary['n_queries_input']}")


if __name__ == "__main__":
    main()
