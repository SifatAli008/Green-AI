#!/usr/bin/env python3
"""
Four retrieval configurations on the GreenPaper 50k medical corpus, evaluated with the
identical leakage-free protocol as kaggle_bge_vs_medcpt.py:

  * queries  = 500 MedQuAD questions held OUT of the corpus build
  * relevance = the chunk mentions the query's disease/condition entity
  * evaluation = retrieval INSIDE each corpus stratum (PubMed, Guidelines, Textbooks,
    NIH health info, PubMed pharmacology), exact cosine over reconstructed vectors
  * metrics   = Recall@3, Hit@3, MRR@3, nDCG@3 + paired bootstrap on every difference

Configurations:
  A  BGE + BM25
  B  MedCPT + BM25
  C  BGE + MedCPT + BM25 (hybrid)
  D  domain-routed BGE/MedCPT + BM25   (dense model chosen per stratum from the
                                        embedder-only comparison, Experiment 1)

Fusion is Reciprocal Rank Fusion (k=60), the repo's own fusion rule (rag_retrieval.py).
Lexical retrieval is the repo's SimpleBM25 (Okapi, k1=1.5, b=0.75). Dense-only (BGE,
MedCPT) and BM25-only are recomputed here as baselines so the whole table is one run.

Indices / corpus (no re-embedding):
  /kaggle/input/**/index_paper_50k.faiss        BAAI/bge-large-en-v1.5 (1024-d)
  /kaggle/input/**/index_paper_50k_medcpt.faiss ncbi/MedCPT-*         (768-d)
  GP_INDEX_ROOT / GP_OUT_DIR override the Kaggle paths for local runs.
"""
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))   # rag_retrieval (repo BM25 / RRF)
sys.path.insert(0, str(HERE))          # kaggle_bge_vs_medcpt (shared protocol)

import faiss
import numpy as np
import torch
from rag_retrieval import SimpleBM25
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoTokenizer

import kaggle_bge_vs_medcpt as base

K = base.K
DEPTH = 100          # candidates per retriever fed into RRF
RRF_K = 60           # repo default (rag_retrieval.reciprocal_rank_fusion)
N_BOOT = base.N_BOOT
SEED = base.SEED
EVAL_STRATA = base.EVAL_STRATA
STRATUM_LABEL = base.STRATUM_LABEL
OUT = Path(os.environ.get("GP_OUT_DIR", "/kaggle/working"))

# Dense model per stratum, taken from the embedder-only experiment (Experiment 1:
# nDCG@3 winner; C and E were statistical ties, BGE kept as the cheaper encoder).
ROUTE = {"A": "bge", "B": "medcpt", "C": "bge", "D": "medcpt", "E": "bge"}

SYSTEMS = ["bge", "medcpt", "bm25", "cfgA", "cfgB", "cfgC", "cfgD"]

PAIRS = [
    ("cfgA", "bge"), ("cfgA", "bm25"),
    ("cfgB", "medcpt"), ("cfgB", "bm25"),
    ("cfgC", "bge"), ("cfgC", "medcpt"),
    ("cfgC", "cfgA"), ("cfgC", "cfgB"),
    ("cfgD", "cfgC"), ("cfgD", "bge"), ("cfgD", "medcpt"),
]


def rrf_multi(rank_lists: Sequence[Sequence[int]], k: int = RRF_K, depth: int = DEPTH) -> List[int]:
    """Reciprocal Rank Fusion of N ranked id lists (repo rule, generalised to N)."""
    scores: Dict[int, float] = {}
    for ids in rank_lists:
        for rank, doc in enumerate(list(ids)[:depth]):
            doc = int(doc)
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=lambda d: scores[d], reverse=True)


def top3_metrics(ranked: Sequence[int], relevant: set) -> Dict[str, float]:
    """score_query expects the retrieved list already mapped to global chunk ids."""
    return base.score_query(list(ranked[:K]), relevant, K)


def mean_metrics(rows: Sequence[Dict[str, float]]) -> Dict[str, float]:
    out = {"n": len(rows)}
    for key in ("recall", "hit", "mrr", "ndcg"):
        vals = [r[key] for r in rows if r[key] == r[key]]
        out[key] = float(np.mean(vals)) if vals else float("nan")
    return out


def cross_fit_routing(records: List[Dict], folds: int = 2) -> Dict:
    """Unbiased estimate of domain routing: pick each domain's dense model on the other
    fold, evaluate on this fold. The ROUTE table above was chosen on this same query set,
    so cfgD on its own is optimistically biased; this number removes that selection bias."""
    domains = sorted({r["domain"] for r in records})
    chosen: Dict[int, Dict[str, str]] = {}
    test_ndcg: List[float] = []
    test_hit: List[float] = []
    for fold in range(folds):
        train = [r for r in records if r["qi"] % folds != fold]
        test = [r for r in records if r["qi"] % folds == fold]
        pick = {}
        for dom in domains:
            tr = [r for r in train if r["domain"] == dom]
            # cfgA and cfgB differ only in which dense model feeds RRF, so choosing
            # between them IS choosing the routed dense model for cfgD.
            pick[dom] = max(("cfgA", "cfgB"),
                            key=lambda s: float(np.mean([r[f"{s}_ndcg3"] for r in tr])))
        chosen[fold] = pick
        for r in test:
            s = pick[r["domain"]]
            test_ndcg.append(r[f"{s}_ndcg3"])
            test_hit.append(r[f"{s}_hit3"])
    return {"fold_router": {str(k): v for k, v in chosen.items()},
            "n_query_domain_pairs": len(test_ndcg),
            "ndcg@3": round(float(np.mean(test_ndcg)), 4),
            "hit@3": round(float(np.mean(test_hit)), 4)}


def main() -> None:
    t_start = time.time()
    chunks_path = base.find_file("chunks_paper_50k.jsonl")
    bge_path = base.find_file("index_paper_50k.faiss")
    medcpt_path = base.find_file("index_paper_50k_medcpt.faiss")
    holdout_path = base.find_file("medquad_test_holdout.jsonl")
    print(f"chunks: {chunks_path}\nbge: {bge_path}\nmedcpt: {medcpt_path}\nholdout: {holdout_path}",
          flush=True)

    chunks = [json.loads(l) for l in chunks_path.open(encoding="utf-8") if l.strip()]
    strata = [c["stratum"] for c in chunks]
    texts = [f"{c.get('title', '')} {c.get('text', '')}" for c in chunks]
    print(f"Loaded {len(chunks)} chunks | strata={dict((s, strata.count(s)) for s in EVAL_STRATA)}",
          flush=True)

    bge_idx = faiss.read_index(str(bge_path))
    medcpt_idx = faiss.read_index(str(medcpt_path))
    for name, idx in (("bge", bge_idx), ("medcpt", medcpt_idx)):
        if idx.ntotal != len(chunks):
            raise RuntimeError(f"{name} ntotal={idx.ntotal} != chunks={len(chunks)}")
    bge_mat = base.l2norm(bge_idx.reconstruct_n(0, bge_idx.ntotal))
    medcpt_mat = base.l2norm(medcpt_idx.reconstruct_n(0, medcpt_idx.ntotal))
    print(f"bge d={bge_mat.shape[1]} | medcpt d={medcpt_mat.shape[1]}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}; loading encoders", flush=True)
    bge_model = SentenceTransformer(base.BGE_MODEL, device=device)
    mc_tok = AutoTokenizer.from_pretrained(base.MEDCPT_QUERY_MODEL)
    mc_mod = AutoModel.from_pretrained(base.MEDCPT_QUERY_MODEL).to(device).eval()

    # ---- queries + model-independent judgments (identical to Experiment 1) ----
    holdout = [json.loads(l) for l in holdout_path.open(encoding="utf-8") if l.strip()]
    queries: List[str] = []
    alias_list: List[List[str]] = []
    qtypes: List[str] = []
    for row in holdout:
        aliases, qtype = base.extract_aliases(row.get("question", ""))
        if not aliases:
            continue
        queries.append(row["question"])
        alias_list.append(aliases)
        qtypes.append(qtype or "unknown")
    print(f"held-out: {len(holdout)} | usable: {len(queries)}", flush=True)

    padded_texts = [f" {base.norm(t)} " for t in texts]
    gold: List[Dict[str, set]] = []
    t0 = time.time()
    for qi, aliases in enumerate(alias_list):
        needles = base.build_gold_patterns(aliases)
        per_stratum: Dict[str, set] = {s: set() for s in EVAL_STRATA}
        for i, txt in enumerate(padded_texts):
            if any(n in txt for n in needles):
                per_stratum[strata[i]].add(i)
        gold.append(per_stratum)
        if (qi + 1) % 200 == 0:
            print(f"  gold {qi + 1}/{len(alias_list)} ({time.time() - t0:.0f}s)", flush=True)
    coverage = {s: sum(1 for g in gold if g[s]) for s in EVAL_STRATA}
    print(f"coverage per stratum: {coverage}", flush=True)

    bge_q = base.encode_bge(bge_model, queries, device)
    mc_q = base.encode_medcpt(mc_tok, mc_mod, queries, device)
    print(f"encoded {len(queries)} queries", flush=True)

    # ---- per-stratum retrieval, then the four configurations ------------------
    recs: Dict[str, List[Dict]] = {s: [] for s in SYSTEMS}
    records: List[Dict] = []

    for stratum in EVAL_STRATA:
        label = STRATUM_LABEL[stratum]
        q_idx = [i for i, g in enumerate(gold) if g[stratum]]
        if not q_idx:
            continue
        chunk_idx = np.array([i for i, s in enumerate(strata) if s == stratum], dtype=np.int64)
        local_to_global = {int(local): int(glob) for local, glob in enumerate(chunk_idx)}

        bge_top = base.top_k_rows(bge_q[q_idx] @ bge_mat[chunk_idx].T, DEPTH)
        mc_top = base.top_k_rows(mc_q[q_idx] @ medcpt_mat[chunk_idx].T, DEPTH)

        t0 = time.time()
        bm = SimpleBM25([texts[i] for i in chunk_idx])
        bm_top = [[i for i, _ in bm.top_n(queries[qi], DEPTH)] for qi in q_idx]
        bm_build_s = time.time() - t0
        print(f"\n== {label}: {len(q_idx)} queries | candidates={len(chunk_idx)} | "
              f"bm25 {bm_build_s:.0f}s", flush=True)

        for row, qi in enumerate(q_idx):
            rel = gold[qi][stratum]
            b_ids = [int(j) for j in bge_top[row]]
            m_ids = [int(j) for j in mc_top[row]]
            l_ids = list(bm_top[row])

            ranked = {
                "bge": b_ids,
                "medcpt": m_ids,
                "bm25": l_ids,
                "cfgA": rrf_multi([b_ids, l_ids]),
                "cfgB": rrf_multi([m_ids, l_ids]),
                "cfgC": rrf_multi([b_ids, m_ids, l_ids]),
                "cfgD": rrf_multi([b_ids if ROUTE[stratum] == "bge" else m_ids, l_ids]),
            }
            rec = {"domain": label, "stratum": stratum, "qi": qi, "qtype": qtypes[qi],
                   "n_relevant": len(rel), "routed_to": ROUTE[stratum]}
            for sysname, ids in ranked.items():
                sc = top3_metrics([local_to_global[int(j)] for j in ids], rel)
                recs[sysname].append(sc)
                for met in ("recall", "hit", "mrr", "ndcg"):
                    rec[f"{sysname}_{met}3"] = sc[met]
            records.append(rec)

        del bm
        for sysname in SYSTEMS:
            m = mean_metrics(recs[sysname][-len(q_idx):])
            print(f"   {sysname:<6} R@3={m['recall']:.4f} Hit@3={m['hit']:.4f} "
                  f"MRR@3={m['mrr']:.4f} nDCG@3={m['ndcg']:.4f}", flush=True)

    # ---- summaries -----------------------------------------------------------
    by_domain: Dict[str, Dict] = {}
    for stratum in EVAL_STRATA:
        label = STRATUM_LABEL[stratum]
        dom_recs = [r for r in records if r["stratum"] == stratum]
        if not dom_recs:
            continue
        block: Dict = {"n_queries": len(dom_recs), "systems": {},
                       "routed_to": ROUTE[stratum]}
        for sysname in SYSTEMS:
            rows = [{"recall": r[f"{sysname}_recall3"], "hit": r[f"{sysname}_hit3"],
                     "mrr": r[f"{sysname}_mrr3"], "ndcg": r[f"{sysname}_ndcg3"]} for r in dom_recs]
            m = mean_metrics(rows)
            block["systems"][sysname] = {
                "recall@3": round(m["recall"], 4), "hit@3": round(m["hit"], 4),
                "mrr@3": round(m["mrr"], 4), "ndcg@3": round(m["ndcg"], 4),
            }
        by_domain[label] = block

    pooled: Dict = {"n_query_domain_pairs": len(records), "systems": {}, "comparisons": {}}
    for sysname in SYSTEMS:
        rows = [{"recall": r[f"{sysname}_recall3"], "hit": r[f"{sysname}_hit3"],
                 "mrr": r[f"{sysname}_mrr3"], "ndcg": r[f"{sysname}_ndcg3"]} for r in records]
        m = mean_metrics(rows)
        pooled["systems"][sysname] = {
            "recall@3": round(m["recall"], 4), "hit@3": round(m["hit"], 4),
            "mrr@3": round(m["mrr"], 4), "ndcg@3": round(m["ndcg"], 4),
        }
    for hi, lo in PAIRS:
        pooled["comparisons"][f"{hi}_minus_{lo}"] = {
            met: base.paired_bootstrap([r[f"{hi}_{met}3"] for r in records],
                                       [r[f"{lo}_{met}3"] for r in records], N_BOOT, SEED)
            for met in ("recall", "hit", "mrr", "ndcg")
        }

    # per-domain bootstrap for the same pairs (the routing decision lives per domain)
    for label, block in by_domain.items():
        dom_recs = [r for r in records if r["domain"] == label]
        block["comparisons"] = {
            f"{hi}_minus_{lo}": {
                met: base.paired_bootstrap([r[f"{hi}_{met}3"] for r in dom_recs],
                                           [r[f"{lo}_{met}3"] for r in dom_recs], N_BOOT, SEED)
                for met in ("recall", "hit", "mrr", "ndcg")
            } for hi, lo in PAIRS
        }

    results = {
        "meta": {
            "protocol": "identical to kaggle_bge_vs_medcpt.py (held-out MedQuAD, entity gold)",
            "n_queries": len(queries), "n_chunks": len(chunks), "k": K,
            "fusion": f"reciprocal rank fusion, k={RRF_K}, depth={DEPTH}",
            "bm25": "rag_retrieval.SimpleBM25 (Okapi k1=1.5 b=0.75)",
            "bge_model": base.BGE_MODEL, "medcpt_query_model": base.MEDCPT_QUERY_MODEL,
            "routing": ROUTE,
            "configs": {
                "cfgA": "BGE + BM25", "cfgB": "MedCPT + BM25",
                "cfgC": "BGE + MedCPT + BM25", "cfgD": "domain-routed BGE/MedCPT + BM25",
            },
            "coverage": coverage,
        },
        "by_domain": by_domain,
        "pooled": pooled,
        "routing_crossfit": cross_fit_routing(records),
        "per_query": records,
    }

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fusion_configs_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    import csv
    with (OUT / "fusion_configs_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["domain", "system", "config", "n_queries",
                    "recall@3", "hit@3", "mrr@3", "ndcg@3"])
        desc = results["meta"]["configs"]
        for label, block in by_domain.items():
            for sysname, d in block["systems"].items():
                w.writerow([label, sysname, desc.get(sysname, sysname), block["n_queries"],
                            d["recall@3"], d["hit@3"], d["mrr@3"], d["ndcg@3"]])
        for sysname, d in pooled["systems"].items():
            w.writerow(["ALL(pooled)", sysname, desc.get(sysname, sysname),
                        pooled["n_query_domain_pairs"],
                        d["recall@3"], d["hit@3"], d["mrr@3"], d["ndcg@3"]])

    fields = ["domain", "stratum", "qi", "qtype", "n_relevant", "routed_to"] + \
             [f"{s}_{m}3" for s in SYSTEMS for m in ("recall", "hit", "mrr", "ndcg")]
    with (OUT / "fusion_configs_per_query.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in records:
            w.writerow({k: r[k] for k in fields})

    print("\n=== pooled (874 query-domain pairs) ===", flush=True)
    for sysname, d in pooled["systems"].items():
        print(f"{sysname:<6} R@3={d['recall@3']:.4f} Hit@3={d['hit@3']:.4f} "
              f"MRR@3={d['mrr@3']:.4f} nDCG@3={d['ndcg@3']:.4f}", flush=True)
    print(f"\nrouting cross-fit: {json.dumps(results['routing_crossfit'])}", flush=True)
    print(f"\nTotal wall time: {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
