#!/usr/bin/env python3
"""
Build T1 extended RAG corpus: ~1,000 documents -> ~5,000–6,000 chunks.

Keeps the IEEE paper 115-doc set as a subset, then adds:
  - extra domain-balanced PubMed abstracts
  - MedQuAD answer documents (consumer/FAQ alignment)
  - extended public guidelines (CDC / NHS / NICE / WHO / NIH)

Chunking matches the paper: 512 tokens / 100 overlap (MiniLM tokenizer).
Leakage: exclude PubMedQA pubids; MedQuAD indexes answer text only.

Usage:
  python build_t1_extended_corpus.py \\
    --out kaggle_working/rag_index/chunks_paper_t1.jsonl \\
    --manifest_out kaggle_working/rag_index/paper_t1_corpus_stats.json

Then:
  python build_rag_index.py --input .../chunks_paper_t1.jsonl --out_dir .../_t1_tmp \\
    --add_chunk_metadata
  # rename index.faiss -> index_paper_t1.faiss (see build_all_rag_indexes.py)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

import build_paper_corpus as bpc

_T1_MANIFEST_PATH = os.path.join(os.path.dirname(__file__), "paper_corpus_t1_manifest.json")
_WS = re.compile(r"\s+")


def _load_t1_manifest() -> Dict[str, Any]:
    with open(_T1_MANIFEST_PATH, encoding="utf-8") as f:
        return json.load(f)


def _norm_text(s: str) -> str:
    return _WS.sub(" ", (s or "").strip().lower())


def _fingerprint(s: str, n: int = 160) -> str:
    return hashlib.sha256(_norm_text(s)[:2000].encode("utf-8")).hexdigest()[:n]


def _load_pubmedqa_context_fps() -> Set[str]:
    from datasets import load_dataset

    fps: Set[str] = set()
    ds = None
    for repo in ("qiaojin/PubMedQA", "pubmed_qa"):
        try:
            ds = load_dataset(repo, "pqa_labeled", split="train")
            break
        except Exception as ex:
            print(f"  PubMedQA fingerprints via {repo!r} failed: {ex}", flush=True)
    if ds is None:
        return fps
    for row in ds:
        ctx = row.get("context")
        if isinstance(ctx, dict):
            parts = ctx.get("contexts") or []
            blob = " ".join(str(p) for p in parts)
        else:
            blob = str(ctx or "")
        for block in (blob, str(row.get("long_answer") or ""), str(row.get("question") or "")):
            if len(block) > 80:
                fps.add(_fingerprint(block))
    print(f"PubMedQA context fingerprints: {len(fps)}", flush=True)
    return fps


def _leaks_benchmark(fps: Set[str], text: str) -> bool:
    if not fps or len(text) < 80:
        return False
    return _fingerprint(text) in fps


def _load_guideline_documents_from_manifest(manifest: Dict[str, Any]) -> List[Dict[str, str]]:
    docs: List[Dict[str, str]] = []
    for g in manifest.get("guidelines", []):
        url = str(g.get("url") or "").strip()
        doc_id = str(g.get("doc_id") or "").strip()
        title = str(g.get("title") or doc_id)
        section = str(g.get("section") or "guideline")
        print(f"Fetching guideline {doc_id} ...", flush=True)
        body = bpc._fetch_url_text(url) if url else ""
        if len(body) < 500:
            body = (
                f"{title}. Public clinical guidance summary for research corpus construction. "
                "Follow local clinical guidelines, licensed product labeling, and specialist advice. "
                "This placeholder is used only when the live page fetch fails."
            )
        docs.append(
            {
                "doc_id": doc_id,
                "pmid": "",
                "title": title,
                "section": section,
                "text": body[:120_000],
                "domain": "general",
                "source_kind": "guideline",
            }
        )
    return docs


def _load_paper_base_pubmed(n: int = 112) -> List[Dict[str, str]]:
    docs = bpc._load_pubmed_documents(n)
    for d in docs:
        d["source_kind"] = "paper_pubmed"
    return docs


def _load_extra_pubmed_domain_balanced(
    *,
    n_docs: int,
    domain_quotas: Dict[str, int],
    excluded_pmids: Set[str],
    already: Set[str],
    context_fps: Set[str],
    max_scan: int = 600_000,
) -> List[Dict[str, str]]:
    from datasets import load_dataset

    quotas = {k: int(v) for k, v in domain_quotas.items()}
    buckets: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    need_total = n_docs
    print(
        f"Streaming extra PubMed abstracts (need {need_total}, quotas={quotas})...",
        flush=True,
    )
    ds = load_dataset("slinusc/PubMedAbstractsSubset", split="train", streaming=True)
    scanned = 0
    for row in ds:
        scanned += 1
        if scanned > max_scan:
            break
        if sum(len(v) for v in buckets.values()) >= need_total * 3:
            # enough surplus to pick longest per domain
            if all(len(buckets.get(d, [])) >= max(quotas.get(d, 0), 1) for d in quotas):
                break
        pmid = str(row.get("PMID") or row.get("pmid") or "").strip()
        if not pmid or pmid in excluded_pmids or pmid in already:
            continue
        title = str(row.get("title") or "").strip()
        abstract = str(row.get("abstract") or "").strip()
        body = f"{title}\n\n{abstract}".strip()
        if len(body) < 400:
            continue
        if _leaks_benchmark(context_fps, body):
            continue
        domain = bpc._domain_label(body)
        if len(buckets[domain]) >= quotas.get(domain, 0) * 4 and quotas.get(domain, 0) > 0:
            continue
        buckets[domain].append(
            {
                "doc_id": f"pubmed_{pmid}",
                "pmid": pmid,
                "title": title[:200],
                "section": "abstract",
                "text": body,
                "domain": domain,
                "source_kind": "extra_pubmed",
            }
        )
        if scanned % 50_000 == 0:
            filled = {d: len(buckets[d]) for d in sorted(buckets)}
            print(f"  scan={scanned} bucket_sizes={filled}", flush=True)

    picked: List[Dict[str, str]] = []
    for domain, quota in quotas.items():
        cand = sorted(buckets.get(domain, []), key=lambda d: -len(d["text"]))
        for doc in cand[:quota]:
            if doc["pmid"] in already:
                continue
            already.add(doc["pmid"])
            picked.append(doc)
            if len(picked) >= n_docs:
                return picked

    # fill remainder from any domain
    leftover: List[Dict[str, str]] = []
    for domain, cand in buckets.items():
        for doc in cand:
            if doc["pmid"] in already:
                continue
            leftover.append(doc)
    leftover.sort(key=lambda d: -len(d["text"]))
    for doc in leftover:
        if len(picked) >= n_docs:
            break
        already.add(doc["pmid"])
        picked.append(doc)

    print(f"Extra PubMed documents: {len(picked)}", flush=True)
    return picked


def _select_domain_balanced(
    candidates: List[Dict[str, str]],
    *,
    n_docs: int,
    domains: Optional[List[str]] = None,
) -> List[Dict[str, str]]:
    """Round-robin pick across domains so no specialty dominates."""
    domains = domains or list(bpc._DOMAIN_KEYWORDS.keys())
    buckets: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for d in candidates:
        buckets[str(d.get("domain") or "general")].append(d)
    for d in buckets:
        buckets[d].sort(key=lambda x: -len(x.get("text") or ""))
    picked: List[Dict[str, str]] = []
    seen: Set[str] = set()
    while len(picked) < n_docs:
        progressed = False
        for dom in domains:
            if len(picked) >= n_docs:
                break
            while buckets.get(dom):
                doc = buckets[dom].pop(0)
                did = doc["doc_id"]
                if did in seen:
                    continue
                seen.add(did)
                picked.append(doc)
                progressed = True
                break
        if not progressed:
            break
    return picked


def _load_medquad_answer_docs(
    *,
    n_docs: int,
    context_fps: Set[str],
) -> List[Dict[str, str]]:
    from datasets import load_dataset

    ds = load_dataset("keivalya/MedQuad-MedicalQnADataset", split="train")
    print(f"MedQuad rows: {len(ds)} (selecting {n_docs} domain-balanced answer docs)...", flush=True)
    seen_fp: Set[str] = set()
    candidates: List[Dict[str, str]] = []
    for i, row in enumerate(ds):
        ans = str(row.get("Answer") or "").strip()
        if len(ans) < 200:
            continue
        if _leaks_benchmark(context_fps, ans):
            continue
        fp = _fingerprint(ans)
        if fp in seen_fp:
            continue
        seen_fp.add(fp)
        qtype = str(row.get("qtype") or "general")
        candidates.append(
            {
                "doc_id": f"medquad_{i}",
                "pmid": "",
                "title": f"MedQuad: {qtype}",
                "section": qtype,
                "text": ans[:80_000],
                "domain": bpc._domain_label(ans),
                "source_kind": "medquad",
            }
        )
    docs = _select_domain_balanced(candidates, n_docs=n_docs)
    print(
        f"MedQuad answer documents: {len(docs)} "
        f"(from {len(candidates)} candidates, domain-balanced)",
        flush=True,
    )
    return docs


def _chunk_documents(
    documents: List[Dict[str, str]],
    tokenizer: Any,
    *,
    chunk_tokens: int,
    overlap_tokens: int,
    target_chunks: int,
) -> List[Dict[str, Any]]:
    all_chunks: List[Dict[str, Any]] = []
    # Guidelines first, then paper pubmed, then extras (stable for ablation overlap)
    order_key = {"guideline": 0, "paper_pubmed": 1, "extra_pubmed": 2, "medquad": 3}
    ordered = sorted(
        documents,
        key=lambda d: (order_key.get(str(d.get("source_kind") or ""), 9), d.get("doc_id", "")),
    )
    for doc in ordered:
        if len(all_chunks) >= target_chunks:
            break
        for ch in bpc._sliding_token_chunks(
            doc,
            tokenizer,
            chunk_tokens=chunk_tokens,
            step_tokens=overlap_tokens,
        ):
            ch["domain"] = doc.get("domain", "general")
            ch["source_kind"] = doc.get("source_kind", "")
            all_chunks.append(ch)
            if len(all_chunks) >= target_chunks:
                break
    return all_chunks


def build_t1_chunks(
    *,
    target_docs: int = 1000,
    target_chunks: int = 5500,
    chunk_tokens: int = 512,
    overlap_tokens: int = 100,
    skip_guideline_fetch: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], List[Dict[str, str]]]:
    manifest = _load_t1_manifest()
    quotas = manifest.get("source_quotas") or {}
    domain_quotas = manifest.get("domain_quotas_extra_pubmed") or {
        "cardiology": 100,
        "endocrinology": 100,
        "neurology": 100,
        "oncology": 100,
        "immunology": 100,
        "general": 120,
    }
    n_paper_pubmed = 112
    n_extra_pubmed = int(quotas.get("extra_pubmed_docs", 620))
    n_medquad = int(quotas.get("medquad_answer_docs", 220))

    excluded = bpc._excluded_pubmedqa_pmids()
    print(f"Excluded PubMedQA PMIDs: {len(excluded)}", flush=True)
    context_fps = _load_pubmedqa_context_fps()

    paper_pubmed = _load_paper_base_pubmed(n_paper_pubmed)
    already_pmids = {d["pmid"] for d in paper_pubmed if d.get("pmid")}

    if skip_guideline_fetch:
        guideline_docs = []
        for g in manifest.get("guidelines", []):
            guideline_docs.append(
                {
                    "doc_id": str(g.get("doc_id") or ""),
                    "pmid": "",
                    "title": str(g.get("title") or ""),
                    "section": str(g.get("section") or "guideline"),
                    "text": (
                        f"{g.get('title')}. Public clinical guidance placeholder for offline corpus build."
                    ),
                    "domain": "general",
                    "source_kind": "guideline",
                }
            )
    else:
        guideline_docs = _load_guideline_documents_from_manifest(manifest)

    extra_pubmed = _load_extra_pubmed_domain_balanced(
        n_docs=n_extra_pubmed,
        domain_quotas=domain_quotas,
        excluded_pmids=excluded,
        already=already_pmids,
        context_fps=context_fps,
    )
    medquad_docs = _load_medquad_answer_docs(n_docs=n_medquad, context_fps=context_fps)

    documents = paper_pubmed + guideline_docs + extra_pubmed + medquad_docs
    # Deduplicate by doc_id
    uniq: List[Dict[str, str]] = []
    seen_ids: Set[str] = set()
    for d in documents:
        did = d["doc_id"]
        if did in seen_ids:
            continue
        seen_ids.add(did)
        uniq.append(d)
    documents = uniq

    if len(documents) > target_docs:
        # Prefer keeping paper base + guidelines, trim medquad then extra pubmed
        keep_kinds = {"paper_pubmed", "guideline"}
        core = [d for d in documents if d.get("source_kind") in keep_kinds]
        rest = [d for d in documents if d.get("source_kind") not in keep_kinds]
        need = max(0, target_docs - len(core))
        documents = core + rest[:need]

    print(f"T1 documents assembled: {len(documents)} (target ~{target_docs})", flush=True)

    tokenizer = bpc._get_tokenizer()
    all_chunks = _chunk_documents(
        documents,
        tokenizer,
        chunk_tokens=chunk_tokens,
        overlap_tokens=overlap_tokens,
        target_chunks=target_chunks,
    )

    kind_counts: Dict[str, int] = defaultdict(int)
    domain_counts: Dict[str, int] = defaultdict(int)
    for d in documents:
        kind_counts[str(d.get("source_kind") or "unknown")] += 1
        domain_counts[str(d.get("domain") or "general")] += 1

    stats: Dict[str, Any] = {
        "profile": "paper_t1",
        "n_documents": len(documents),
        "n_chunks": len(all_chunks),
        "target_docs": target_docs,
        "target_chunks": target_chunks,
        "chunk_tokens": chunk_tokens,
        "overlap_tokens": overlap_tokens,
        "overlap_ratio": round(overlap_tokens / chunk_tokens, 4),
        "chunking": "sliding_token_windows_512_100",
        "documents_by_source_kind": dict(kind_counts),
        "documents_by_domain": dict(domain_counts),
        "n_excluded_pubmedqa_pmids": len(excluded),
        "manifest": _T1_MANIFEST_PATH,
    }

    lo = int(target_chunks * 0.9)
    hi = int(target_chunks * 1.1)
    if not (lo <= len(all_chunks) <= hi):
        print(
            f"WARNING: chunk count {len(all_chunks)} outside soft band [{lo}, {hi}].",
            flush=True,
        )
    if not (950 <= len(documents) <= 1050):
        print(
            f"WARNING: document count {len(documents)} outside soft band [950, 1050].",
            flush=True,
        )
    return all_chunks, stats, documents


def _doc_id_from_chunk_source(src: str) -> str:
    src = str(src or "")
    if src.startswith("guideline_"):
        # guideline_cdc_diabetes or guideline_fda_diabetes
        parts = src.split("_")
        # strip sliding suffixes _sN
        while parts and re.fullmatch(r"s\d+", parts[-1] or ""):
            parts.pop()
        return "_".join(parts)
    base = re.sub(r"_s\d+$", "", src)
    base = re.sub(r"_\d+$", "", base) if base.startswith("pubmed_") else base
    if base.startswith("medquad_"):
        return re.sub(r"_s\d+$", "", src.split("_c")[0]) if "_c" in src else re.sub(r"_s\d+$", "", src)
    return base


def main() -> None:
    p = argparse.ArgumentParser(description="Build T1 extended paper RAG corpus (~1000 docs / ~5500 chunks)")
    p.add_argument(
        "--out",
        default=os.path.join("kaggle_working", "rag_index", "chunks_paper_t1.jsonl"),
    )
    p.add_argument("--target_docs", type=int, default=1000)
    p.add_argument("--target_chunks", type=int, default=5500)
    p.add_argument("--chunk_tokens", type=int, default=512)
    p.add_argument("--overlap_tokens", type=int, default=100)
    p.add_argument(
        "--manifest_out",
        default=os.path.join("kaggle_working", "rag_index", "paper_t1_corpus_stats.json"),
    )
    p.add_argument(
        "--skip_guideline_fetch",
        action="store_true",
        help="Use short placeholders instead of fetching guideline URLs (offline/CI).",
    )
    args = p.parse_args()

    chunks, stats, documents = build_t1_chunks(
        target_docs=args.target_docs,
        target_chunks=args.target_chunks,
        chunk_tokens=args.chunk_tokens,
        overlap_tokens=args.overlap_tokens,
        skip_guideline_fetch=args.skip_guideline_fetch,
    )
    if not chunks:
        print("No chunks produced.", file=sys.stderr)
        sys.exit(2)

    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for ch in chunks:
            row = {
                k: ch[k]
                for k in ("source", "title", "section", "pmid", "chunk_id", "char_offset", "text")
                if k in ch
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    sources_path = os.path.join(os.path.dirname(out_path) or ".", "paper_t1_source_manifest.jsonl")
    with open(sources_path, "w", encoding="utf-8") as mf:
        for d in documents:
            mf.write(
                json.dumps(
                    {
                        "doc_id": d.get("doc_id", ""),
                        "pmid": d.get("pmid", ""),
                        "title": d.get("title", ""),
                        "section": d.get("section", ""),
                        "domain": d.get("domain", ""),
                        "source_kind": d.get("source_kind", ""),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    stats["source_manifest"] = sources_path
    stats["unique_doc_ids"] = len(documents)

    stats_path = os.path.abspath(args.manifest_out)
    os.makedirs(os.path.dirname(stats_path) or ".", exist_ok=True)
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(
        f"Wrote {len(chunks)} chunks from {len(documents)} documents -> {out_path}\n"
        f"  overlap: {args.overlap_tokens}/{args.chunk_tokens}\n"
        f"  stats: {stats_path}\n"
        f"  sources: {sources_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
