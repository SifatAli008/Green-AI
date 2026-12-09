#!/usr/bin/env python3
"""
BGE-large-en-v1.5 vs MedCPT retrieval comparison on the GreenPaper 50k medical corpus.

Design (leakage-free):
  * Queries are the 500 MedQuAD questions held OUT of the corpus build
    (medquad_test_holdout.jsonl) -> no query text appears in any indexed chunk.
  * Relevance is judged model-independently: a chunk is relevant to a query if it
    mentions the query's disease/condition entity (word-boundary match on
    title+text). Aliases are expanded from MedQuAD's "X (also known as Y)" /
    "Parasites - X" naming conventions.
  * Retrieval is evaluated separately INSIDE each corpus stratum so that
    "PubMed / Guidelines / Textbooks / NIH" are distinct retrieval tasks:
    A = PubMed abstracts, B = clinical guidelines, C = medical textbooks,
    D = NIH/MedQuAD consumer health, E = PubMed pharmacology.
  * Both indexes are queried with their official query encoders
    (BGE: retrieval instruction prefix; MedCPT: MedCPT-Query-Encoder, CLS pooling).
  * Metrics: Recall@3, Hit@3, MRR@3, nDCG@3 + paired bootstrap CI on the
    BGE - MedCPT difference.

Indexes are read from attached kernel sources (no re-embedding):
  /kaggle/input/**/index_paper_50k.faiss       (BAAI/bge-large-en-v1.5, 1024-d)
  /kaggle/input/**/index_paper_50k_medcpt.faiss (ncbi/MedCPT-*, 768-d)
"""
import subprocess
import sys
from pathlib import Path

if Path("/kaggle/input").is_dir():
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q",
        "faiss-cpu", "sentence-transformers>=3.0.0", "transformers",
    ])

import json
import math
import os
import random
import re
import time
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoTokenizer

WORKDIR = Path(os.environ.get("GP_OUT_DIR", "/kaggle/working"))
K = 3
N_BOOT = 1000
SEED = 42

STRATUM_LABEL = {
    "A": "PubMed",
    "B": "Clinical Guidelines",
    "C": "Medical Textbooks",
    "D": "NIH Health Information",
    "E": "PubMed Pharmacology",
}
EVAL_STRATA = ["A", "B", "C", "D", "E"]

BGE_MODEL = "BAAI/bge-large-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
MEDCPT_QUERY_MODEL = "ncbi/MedCPT-Query-Encoder"
MEDCPT_ARTICLE_MODEL = "ncbi/MedCPT-Article-Encoder"

_WS_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9 ]+")

# MedQuAD question templates -> (entity pattern, qtype)
_TEMPLATES: List[Tuple[str, str]] = [
    (r"^what (?:causes|is the cause of|are the causes of) (.+?)\s*\?*$", "cause"),
    (r"^what are the treatments? (?:for|of) (.+?)\s*\?*$", "treatment"),
    (r"^how (?:is|are) (.+?) treated\s*\?*$", "treatment"),
    (r"^how to (?:diagnose|treat) (.+?)\s*\?*$", "diagnosis"),
    (r"^what are the (?:symptoms?|signs?) (?:of|for) (.+?)\s*\?*$", "symptom"),
    (r"^who is at risk for (.+?)\s*\?*$", "susceptibility"),
    (r"^what are the (?:risk factors for|chances of getting) (.+?)\s*\?*$", "susceptibility"),
    (r"^what are the (?:genetic changes?|genes?) (?:related to|associated with|in) (.+?)\s*\?*$", "genetic"),
    (r"^what are the stages of (.+?)\s*\?*$", "stages"),
    (r"^what are the complications of (.+?)\s*\?*$", "complications"),
    (r"^what (?:exams|tests) (?:and tests )?(?:are used )?to diagnose (.+?)\s*\?*$", "exams"),
    (r"^how (?:can|is) (.+?) (?:be )?prevent(?:ed)?\s*\?*$", "prevention"),
    (r"^what is the outlook for (.+?)\s*\?*$", "prognosis"),
    (r"^is (.+?) inherited\s*\?*$", "inheritance"),
    (r"^how many people are affected by (.+?)\s*\?*$", "frequency"),
    (r"^what is the pathophysiology of (.+?)\s*\?*$", "pathophysiology"),
    (r"^what (?:is|are) (?:the )?(.+?)\s*\?*$", "info"),
]


def norm(s: str) -> str:
    return _WS_RE.sub(" ", _NON_ALNUM_RE.sub(" ", (s or "").lower())).strip()


def find_file(name: str) -> Path:
    # Kaggle attaches kernel sources under /kaggle/input; GP_INDEX_ROOT allows a local run.
    root = Path(os.environ.get("GP_INDEX_ROOT", "/kaggle/input"))
    hits = sorted(root.rglob(name))
    if not hits:
        raise FileNotFoundError(f"Missing {name} under {root}")
    return hits[0]


def extract_aliases(question: str) -> Tuple[List[str], Optional[str]]:
    """Return (alias strings, qtype) for a MedQuAD question."""
    q = _WS_RE.sub(" ", (question or "").strip().lower())
    entity, qtype = None, None
    for pat, qt in _TEMPLATES:
        m = re.match(pat, q)
        if m:
            entity = re.sub(r"^(a|an|the)\s+", "", m.group(1).strip(" ?.,;:"))
            qtype = qt
            if len(entity) >= 3:
                break
            entity = None
    if not entity:
        return [], None

    raw: List[str] = [entity]
    for inner in re.findall(r"\(([^)]+)\)", entity):
        raw.append(inner)
            # "also known as X" inside parentheses
        raw.extend(re.findall(r"(?:also known as|formerly|or)\s+([^,;]+)", inner))
    stripped = re.sub(r"\([^)]*\)", " ", entity)
    raw.append(stripped)
    if " - " in stripped:
        raw.append(stripped.split(" - ")[-1])

    aliases: List[str] = []
    for cand in raw:
        cand = norm(cand)
        cand = re.sub(r"^(also known as|a |an |the )", "", cand)
        if len(cand) >= 4 and cand not in aliases:
            aliases.append(cand)
    return aliases, qtype


def build_gold_patterns(aliases: Sequence[str]) -> List[str]:
    """norm() turns every punctuation run into a single space, so testing ' alias ' in a
    space-padded normalized text is exactly word-boundary matching -- and ~50x cheaper
    than compiling a regex and running it over every chunk."""
    return [f" {a} " for a in aliases if a]


def top_k_rows(sims: np.ndarray, k: int) -> np.ndarray:
    """Return (n, k) index matrix of the k largest entries per row, score-desc."""
    if sims.shape[1] <= k:
        return np.argsort(-sims, axis=1)
    part = np.argpartition(sims, -k, axis=1)[:, -k:]
    rows = np.arange(sims.shape[0])[:, None]
    order = np.argsort(-sims[rows, part], axis=1)
    return part[rows, order]


def dcg(binary: Sequence[int], k: int) -> float:
    return sum(rel / math.log2(i + 2) for i, rel in enumerate(binary[:k]))


def score_query(retrieved: Sequence[int], relevant: set, k: int) -> Dict[str, float]:
    top = list(retrieved[:k])
    hits = [1 if c in relevant else 0 for c in top]
    rank = next((i + 1 for i, h in enumerate(hits) if h), None)
    found = sum(1 for c in top if c in relevant)
    idcg = dcg([1] * min(len(relevant), k), k)
    return {
        "recall": found / len(relevant) if relevant else float("nan"),
        "hit": 1.0 if found else 0.0,
        "mrr": (1.0 / rank) if rank else 0.0,
        "ndcg": (dcg(hits, k) / idcg) if idcg > 0 else 0.0,
    }


def mean_metrics(rows: Sequence[Dict[str, float]]) -> Dict[str, float]:
    out = {"n": len(rows)}
    for key in ("recall", "hit", "mrr", "ndcg"):
        vals = [r[key] for r in rows if r[key] == r[key]]
        out[key] = float(np.mean(vals)) if vals else float("nan")
    return out


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n_boot: int = N_BOOT,
                     seed: int = SEED) -> Dict[str, float]:
    a_arr, b_arr = np.asarray(a, float), np.asarray(b, float)
    diff = a_arr - b_arr
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot = diff[idx].mean(axis=1)
    return {
        "delta": float(diff.mean()),
        "ci_low": float(np.percentile(boot, 2.5)),
        "ci_high": float(np.percentile(boot, 97.5)),
        "p_boot_two_sided": float(2 * min((boot <= 0).mean(), (boot >= 0).mean())),
        "wins": int((diff > 1e-9).sum()),
        "losses": int((diff < -1e-9).sum()),
        "ties": int((np.abs(diff) <= 1e-9).sum()),
    }


def l2norm(mat: np.ndarray) -> np.ndarray:
    """faiss.normalize_L2 needs a C-contiguous float32 array in place."""
    out = np.ascontiguousarray(mat, dtype=np.float32)
    faiss.normalize_L2(out)
    return out


def encode_bge(model: SentenceTransformer, texts: Sequence[str], device: str) -> np.ndarray:
    emb = model.encode(
        [BGE_QUERY_PREFIX + t for t in texts],
        batch_size=32, convert_to_numpy=True, normalize_embeddings=True,
        show_progress_bar=False,
    )
    return l2norm(emb)


def encode_medcpt(tok, mod, texts: Sequence[str], device: str) -> np.ndarray:
    out: List[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(texts), 64):
            enc = tok(list(texts[i:i + 64]), truncation=True, padding=True,
                      max_length=512, return_tensors="pt").to(device)
            out.append(mod(**enc).last_hidden_state[:, 0, :].float().cpu().numpy())
    return l2norm(np.vstack(out))


def self_retrieval_check(name: str, index, rows: Sequence[int], emb: np.ndarray) -> Dict:
    """Sanity check: a passage's own encoder output must retrieve that same passage."""
    ranks, sims = [], []
    for pos, row in enumerate(rows):
        d, i = index.search(emb[pos:pos + 1], 10)
        hits = np.where(i[0] == row)[0]
        ranks.append(int(hits[0]) + 1 if len(hits) else 0)
        sims.append(float(d[0][0]))
    return {"index": name, "top1_self": int(sum(1 for r in ranks if r == 1)),
            "n": int(emb.shape[0]), "top_sim": round(float(np.mean(sims)), 4)}


def main() -> None:
    t_start = time.time()
    chunks_path = find_file("chunks_paper_50k.jsonl")
    bge_path = find_file("index_paper_50k.faiss")
    medcpt_path = find_file("index_paper_50k_medcpt.faiss")
    holdout_path = find_file("medquad_test_holdout.jsonl")
    print(f"chunks: {chunks_path}\nbge: {bge_path}\nmedcpt: {medcpt_path}\nholdout: {holdout_path}", flush=True)

    chunks = [json.loads(l) for l in chunks_path.open(encoding="utf-8") if l.strip()]
    strata = [c["stratum"] for c in chunks]
    texts = [f"{c.get('title', '')} {c.get('text', '')}" for c in chunks]
    print(f"Loaded {len(chunks)} chunks | stratum counts: {dict(Counter(strata))}", flush=True)

    bge_idx = faiss.read_index(str(bge_path))
    medcpt_idx = faiss.read_index(str(medcpt_path))
    for name, idx in (("bge", bge_idx), ("medcpt", medcpt_idx)):
        if idx.ntotal != len(chunks):
            raise RuntimeError(f"{name} ntotal={idx.ntotal} != chunks={len(chunks)}")
    print(f"bge nt={bge_idx.ntotal} d={bge_idx.d} | medcpt nt={medcpt_idx.ntotal} d={medcpt_idx.d}", flush=True)

    bge_mat = l2norm(bge_idx.reconstruct_n(0, bge_idx.ntotal))
    medcpt_mat = l2norm(medcpt_idx.reconstruct_n(0, medcpt_idx.ntotal))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}; loading encoders", flush=True)
    bge_model = SentenceTransformer(BGE_MODEL, device=device)
    if device == "cuda":
        bge_model = bge_model.half()
    mc_tok = AutoTokenizer.from_pretrained(MEDCPT_QUERY_MODEL)
    mc_mod = AutoModel.from_pretrained(MEDCPT_QUERY_MODEL).to(device).eval()
    if device == "cuda":
        mc_mod = mc_mod.half()

    # --- data-integrity checks -------------------------------------------------
    rng = random.Random(SEED)
    probe_rows = rng.sample(range(len(chunks)), 5)
    article_tok = AutoTokenizer.from_pretrained(MEDCPT_ARTICLE_MODEL)
    article_mod = AutoModel.from_pretrained(MEDCPT_ARTICLE_MODEL).to(device).eval()
    if device == "cuda":
        article_mod = article_mod.half()
    with torch.no_grad():
        enc = article_tok([chunks[r]["text"] for r in probe_rows], truncation=True,
                          padding=True, max_length=512, return_tensors="pt").to(device)
        probe_emb = article_mod(**enc).last_hidden_state[:, 0, :].float().cpu().numpy()
    probe_emb = l2norm(probe_emb)
    checks = [self_retrieval_check("medcpt", medcpt_idx, probe_rows, probe_emb)]
    checks.append(self_retrieval_check("bge", bge_idx, probe_rows,
                                       l2norm(bge_model.encode([chunks[r]["text"] for r in probe_rows],
                                                               convert_to_numpy=True,
                                                               normalize_embeddings=True))))
    for c in checks:
        print("self-retrieval:", json.dumps(c), flush=True)

    # --- queries + model-independent relevance judgments ----------------------
    holdout = [json.loads(l) for l in holdout_path.open(encoding="utf-8") if l.strip()]
    queries: List[str] = []
    alias_list: List[List[str]] = []
    qtypes: List[str] = []
    no_entity = 0
    for row in holdout:
        aliases, qtype = extract_aliases(row.get("question", ""))
        if not aliases:
            no_entity += 1
            continue
        queries.append(row["question"])
        alias_list.append(aliases)
        qtypes.append(qtype or "unknown")
    print(f"held-out questions: {len(holdout)} | usable: {len(queries)} | no entity: {no_entity}", flush=True)

    padded_texts = [f" {norm(t)} " for t in texts]
    gold: List[Dict[str, set]] = []
    t0 = time.time()
    for qi, aliases in enumerate(alias_list):
        needles = build_gold_patterns(aliases)
        per_stratum: Dict[str, set] = {s: set() for s in EVAL_STRATA}
        for i, txt in enumerate(padded_texts):
            if any(n in txt for n in needles):
                per_stratum[strata[i]].add(i)
        gold.append(per_stratum)
        if (qi + 1) % 100 == 0:
            print(f"  gold {qi + 1}/{len(alias_list)} queries ({time.time() - t0:.0f}s)", flush=True)

    coverage = {s: sum(1 for g in gold if g[s]) for s in EVAL_STRATA}
    print(f"queries with >=1 relevant chunk per stratum: {coverage}", flush=True)

    # --- encode queries with both official query encoders --------------------
    t0 = time.time()
    bge_q = encode_bge(bge_model, queries, device)
    bge_encode_s = time.time() - t0
    t0 = time.time()
    mc_q = encode_medcpt(mc_tok, mc_mod, queries, device)
    mc_encode_s = time.time() - t0
    print(f"encoded {len(queries)} queries: bge {bge_encode_s:.1f}s, medcpt {mc_encode_s:.1f}s", flush=True)

    # --- evaluate per stratum (exact cosine over that stratum only) ----------
    results: Dict = {
        "meta": {
            "bge_model": BGE_MODEL, "medcpt_query_model": MEDCPT_QUERY_MODEL,
            "medcpt_article_model": MEDCPT_ARTICLE_MODEL,
            "n_queries": len(queries), "n_chunks": len(chunks), "k": K,
            "relevance": "same disease/condition entity (word-boundary, title+text)",
            "query_source": "MedQuAD 500-question holdout excluded from corpus build",
            "coverage": coverage, "self_retrieval": checks,
            "bge_encode_s": round(bge_encode_s, 2), "medcpt_encode_s": round(mc_encode_s, 2),
        },
        "by_domain": {},
        "all_domains": {},
        "per_query": [],
    }

    all_rows: Dict[str, List[Dict[str, float]]] = {"bge": [], "medcpt": []}
    per_query_records: List[Dict] = []

    domains = [(s, STRATUM_LABEL[s]) for s in EVAL_STRATA]
    for stratum, label in domains:
        q_idx = [i for i, g in enumerate(gold) if g[stratum]]
        if not q_idx:
            continue
        chunk_idx = np.array([i for i, s in enumerate(strata) if s == stratum], dtype=np.int64)
        bge_p = bge_mat[chunk_idx]
        mc_p = medcpt_mat[chunk_idx]
        bge_map = {int(local): int(glob) for local, glob in enumerate(chunk_idx)}

        bge_sims = bge_q[q_idx] @ bge_p.T
        mc_sims = mc_q[q_idx] @ mc_p.T
        bge_top = top_k_rows(bge_sims, K)
        mc_top = top_k_rows(mc_sims, K)

        rows = {"bge": [], "medcpt": []}
        for row, qi in enumerate(q_idx):
            rel = gold[qi][stratum]
            b_ret = [bge_map[int(j)] for j in bge_top[row]]
            m_ret = [bge_map[int(j)] for j in mc_top[row]]
            b_sc = score_query(b_ret, rel, K)
            m_sc = score_query(m_ret, rel, K)
            rows["bge"].append(b_sc)
            rows["medcpt"].append(m_sc)
            all_rows["bge"].append(b_sc)
            all_rows["medcpt"].append(m_sc)
            per_query_records.append({
                "domain": label, "question": queries[qi], "qtype": qtypes[qi],
                "n_relevant": len(rel),
                "bge_recall3": b_sc["recall"], "bge_mrr3": b_sc["mrr"], "bge_ndcg3": b_sc["ndcg"],
                "medcpt_recall3": m_sc["recall"], "medcpt_mrr3": m_sc["mrr"], "medcpt_ndcg3": m_sc["ndcg"],
            })

        summary = {}
        for model in ("bge", "medcpt"):
            m = mean_metrics(rows[model])
            summary[model] = {
                "n_queries": m["n"],
                "recall@3": round(m["recall"], 4),
                "hit@3": round(m["hit"], 4),
                "mrr@3": round(m["mrr"], 4),
                "ndcg@3": round(m["ndcg"], 4),
            }
        for metric in ("recall", "hit", "mrr", "ndcg"):
            summary[f"bge_minus_medcpt_{metric}@3"] = paired_bootstrap(
                [r[metric] for r in rows["bge"]], [r[metric] for r in rows["medcpt"]])
        summary["n_candidate_chunks"] = int(len(chunk_idx))
        results["by_domain"][label] = summary
        print(f"\n== {label}: {len(q_idx)} queries | candidates={len(chunk_idx)}", flush=True)
        print(f"   BGE   R@3={summary['bge']['recall@3']:.4f} Hit@3={summary['bge']['hit@3']:.4f} "
              f"MRR@3={summary['bge']['mrr@3']:.4f} nDCG@3={summary['bge']['ndcg@3']:.4f}", flush=True)
        print(f"   MedCPT R@3={summary['medcpt']['recall@3']:.4f} Hit@3={summary['medcpt']['hit@3']:.4f} "
              f"MRR@3={summary['medcpt']['mrr@3']:.4f} nDCG@3={summary['medcpt']['ndcg@3']:.4f}", flush=True)

    overall = {}
    for model in ("bge", "medcpt"):
        m = mean_metrics(all_rows[model])
        overall[model] = {
            "n_query_domain_pairs": m["n"],
            "recall@3": round(m["recall"], 4),
            "hit@3": round(m["hit"], 4),
            "mrr@3": round(m["mrr"], 4),
            "ndcg@3": round(m["ndcg"], 4),
        }
        overall[f"{model}_speed"] = {
            "encode_ms_per_query": round((bge_encode_s if model == "bge" else mc_encode_s) * 1000 / max(len(queries), 1), 2)
        }
    for metric in ("recall", "hit", "mrr", "ndcg"):
        overall[f"bge_minus_medcpt_{metric}@3"] = paired_bootstrap(
            [r[metric] for r in all_rows["bge"]], [r[metric] for r in all_rows["medcpt"]])
    results["all_domains"] = overall
    results["per_query"] = per_query_records

    out_json = WORKDIR / "bge_vs_medcpt_results.json"
    WORKDIR.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    import csv
    with (WORKDIR / "bge_vs_medcpt_per_query.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_query_records[0].keys()))
        w.writeheader()
        w.writerows(per_query_records)
    with (WORKDIR / "bge_vs_medcpt_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["domain", "model", "n_queries", "recall@3", "hit@3", "mrr@3", "ndcg@3"])
        for label, summ in list(results["by_domain"].items()) + [("ALL", overall)]:
            for model in ("bge", "medcpt"):
                d = summ[model]
                w.writerow([label, model, d.get("n_queries", d.get("n_query_domain_pairs", "")),
                            d["recall@3"], d["hit@3"], d["mrr@3"], d["ndcg@3"]])

    print("\n" + json.dumps({k: v for k, v in results.items() if k != "per_query"}, indent=2), flush=True)
    print(f"\nTotal wall time: {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
