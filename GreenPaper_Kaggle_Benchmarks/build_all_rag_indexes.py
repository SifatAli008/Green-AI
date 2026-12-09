#!/usr/bin/env python3
"""
Build or verify all RAG corpora + FAISS indexes for paper benchmarks.

Outputs (default under kaggle_working/):
  rag_index/
    chunks.jsonl + index.faiss              — ~25k external (MedQuad + PubMed)
    chunks_paper_556.jsonl + index_paper_556.faiss — 115-doc IEEE corpus
    chunks_paper_t1.jsonl + index_paper_t1.faiss   — T1 ~1000-doc / ~5500-chunk corpus
  rag_index_gold/
    chunks.jsonl + index.faiss + pubmedqa_gold_manifest.json — PubMedQA recall@k

Usage:
  python build_all_rag_indexes.py              # verify only (skip if complete)
  python build_all_rag_indexes.py --rebuild    # rebuild everything
  python build_all_rag_indexes.py --rebuild paper_t1
  python build_all_rag_indexes.py --rebuild gold   # rebuild gold only

Requires: pip install sentence-transformers faiss-cpu datasets transformers
Rebuild of external/paper corpora downloads Hugging Face datasets (network).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent
WORKDIR = ROOT / "kaggle_working"
PRIMARY_DIR = WORKDIR / "rag_index"
GOLD_DIR = WORKDIR / "rag_index_gold"
EMBED = "sentence-transformers/all-MiniLM-L6-v2"


def _run(cmd: List[str], *, cwd: Optional[Path] = None) -> None:
    print(f"\n>> {' '.join(cmd)}", flush=True)
    subprocess.check_call(cmd, cwd=str(cwd or ROOT))


def _count_lines(path: Path) -> int:
    with path.open(encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def _verify_pair(
    label: str,
    chunks_path: Path,
    faiss_path: Path,
) -> Tuple[bool, str]:
    if not chunks_path.is_file():
        return False, f"{label}: missing {chunks_path.name}"
    if not faiss_path.is_file():
        return False, f"{label}: missing {faiss_path.name}"
    try:
        import faiss  # type: ignore
    except ImportError:
        return False, f"{label}: pip install faiss-cpu"
    n_chunks = _count_lines(chunks_path)
    idx = faiss.read_index(str(faiss_path))
    if idx.ntotal != n_chunks:
        return False, f"{label}: FAISS ntotal={idx.ntotal} != chunks={n_chunks}"
    return True, f"{label}: OK ({n_chunks} chunks, dim={idx.d})"


def verify_all() -> bool:
    checks = [
        _verify_pair("primary", PRIMARY_DIR / "chunks.jsonl", PRIMARY_DIR / "index.faiss"),
        _verify_pair(
            "paper_556",
            PRIMARY_DIR / "chunks_paper_556.jsonl",
            PRIMARY_DIR / "index_paper_556.faiss",
        ),
        _verify_pair(
            "paper_t1",
            PRIMARY_DIR / "chunks_paper_t1.jsonl",
            PRIMARY_DIR / "index_paper_t1.faiss",
        ),
        _verify_pair("gold", GOLD_DIR / "chunks.jsonl", GOLD_DIR / "index.faiss"),
    ]
    ok = True
    for good, msg in checks:
        print(msg, flush=True)
        ok = ok and good

    manifest = GOLD_DIR / "pubmedqa_gold_manifest.json"
    if manifest.is_file():
        meta = json.loads(manifest.read_text(encoding="utf-8"))
        print(
            f"gold manifest: eval_holdout={meta.get('n_eval_holdout')} "
            f"corpus={meta.get('n_corpus_for_index')} chunks_file={_count_lines(GOLD_DIR / 'chunks.jsonl')}",
            flush=True,
        )
    stats = PRIMARY_DIR / "paper_corpus_stats.json"
    if stats.is_file():
        meta = json.loads(stats.read_text(encoding="utf-8"))
        print(
            f"paper corpus: docs={meta.get('n_documents')} chunks={meta.get('n_chunks')}",
            flush=True,
        )
    t1_stats = PRIMARY_DIR / "paper_t1_corpus_stats.json"
    if t1_stats.is_file():
        meta = json.loads(t1_stats.read_text(encoding="utf-8"))
        print(
            f"paper_t1 corpus: docs={meta.get('n_documents')} chunks={meta.get('n_chunks')}",
            flush=True,
        )
    return ok


def build_primary(*, force: bool) -> None:
    chunks = PRIMARY_DIR / "chunks.jsonl"
    faiss_p = PRIMARY_DIR / "index.faiss"
    if not force and verify_pair_quiet(chunks, faiss_p):
        print("primary: already built — skip", flush=True)
        return
    PRIMARY_DIR.mkdir(parents=True, exist_ok=True)
    external = PRIMARY_DIR / "external_chunks.jsonl"
    medquad_holdout = WORKDIR / "medquad_test_holdout.jsonl"
    _run(
        [
            sys.executable,
            "build_external_corpus.py",
            "--out",
            str(external),
            "--target_chunks",
            "50000",
            "--medquad_holdout_n",
            "500",
            "--medquad_holdout_seed",
            "42",
            "--medquad_holdout_out",
            str(medquad_holdout),
        ]
    )
    _run(
        [
            sys.executable,
            "build_rag_index.py",
            "--input",
            str(external),
            "--out_dir",
            str(PRIMARY_DIR),
            "--add_chunk_metadata",
            "--embed_model",
            EMBED,
        ]
    )


def _build_sidecar_faiss(out_chunks: Path, faiss_out: Path, *, tmp_name: str) -> None:
    """Embed ``out_chunks`` via build_rag_index into a temp dir, then move index to ``faiss_out``."""
    tmp = PRIMARY_DIR / tmp_name
    if tmp.exists():
        for f in tmp.iterdir():
            f.unlink()
    else:
        tmp.mkdir(parents=True)
    _run(
        [
            sys.executable,
            "build_rag_index.py",
            "--input",
            str(out_chunks),
            "--out_dir",
            str(tmp),
            "--add_chunk_metadata",
            "--embed_model",
            EMBED,
        ]
    )
    (tmp / "index.faiss").replace(faiss_out)
    for f in list(tmp.iterdir()):
        f.unlink()
    tmp.rmdir()


def build_paper(*, force: bool) -> None:
    chunks = PRIMARY_DIR / "chunks_paper_556.jsonl"
    faiss_p = PRIMARY_DIR / "index_paper_556.faiss"
    if not force and verify_pair_quiet(chunks, faiss_p):
        print("paper_556: already built — skip", flush=True)
        return
    PRIMARY_DIR.mkdir(parents=True, exist_ok=True)
    out_chunks = PRIMARY_DIR / "chunks_paper_556.jsonl"
    _run(
        [
            sys.executable,
            "build_paper_corpus.py",
            "--out",
            str(out_chunks),
            "--manifest_out",
            str(PRIMARY_DIR / "paper_corpus_stats.json"),
        ]
    )
    _build_sidecar_faiss(out_chunks, faiss_p, tmp_name="_paper_build_tmp")


def build_paper_t1(*, force: bool) -> None:
    chunks = PRIMARY_DIR / "chunks_paper_t1.jsonl"
    faiss_p = PRIMARY_DIR / "index_paper_t1.faiss"
    if not force and verify_pair_quiet(chunks, faiss_p):
        print("paper_t1: already built — skip", flush=True)
        return
    PRIMARY_DIR.mkdir(parents=True, exist_ok=True)
    out_chunks = PRIMARY_DIR / "chunks_paper_t1.jsonl"
    # Rebuild chunks only if missing/empty; --rebuild paper_t1 with existing JSONL re-embeds only.
    need_chunks = force or (not out_chunks.is_file()) or out_chunks.stat().st_size < 1000
    # If force but chunks look complete (~5500 lines), keep them unless GP_T1_FORCE_CHUNKS=1
    if force and out_chunks.is_file() and out_chunks.stat().st_size > 1_000_000:
        if os.environ.get("GP_T1_FORCE_CHUNKS", "").strip() not in ("1", "true", "True", "yes"):
            need_chunks = False
            print("paper_t1: reusing existing chunks_paper_t1.jsonl (set GP_T1_FORCE_CHUNKS=1 to rebuild)", flush=True)
    if need_chunks:
        _run(
            [
                sys.executable,
                "build_t1_extended_corpus.py",
                "--out",
                str(out_chunks),
                "--manifest_out",
                str(PRIMARY_DIR / "paper_t1_corpus_stats.json"),
                "--target_docs",
                "1000",
                "--target_chunks",
                "5500",
            ]
        )
    _build_sidecar_faiss(out_chunks, faiss_p, tmp_name="_paper_t1_build_tmp")


def promote_t1_to_primary(*, force: bool = True) -> None:
    """Copy T1 sidecar to primary chunks.jsonl + index.faiss (shared Retrieval for all models)."""
    src_chunks = PRIMARY_DIR / "chunks_paper_t1.jsonl"
    src_faiss = PRIMARY_DIR / "index_paper_t1.faiss"
    if not src_chunks.is_file() or not src_faiss.is_file():
        raise FileNotFoundError(
            f"T1 sidecar missing under {PRIMARY_DIR}. Run --rebuild paper_t1 first."
        )
    dst_chunks = PRIMARY_DIR / "chunks.jsonl"
    dst_faiss = PRIMARY_DIR / "index.faiss"
    if (
        not force
        and dst_chunks.is_file()
        and dst_faiss.is_file()
        and dst_chunks.stat().st_size == src_chunks.stat().st_size
    ):
        print("primary: already matches T1 — skip promote", flush=True)
        return
    import shutil

    shutil.copy2(src_chunks, dst_chunks)
    shutil.copy2(src_faiss, dst_faiss)
    # Keep a backup pointer stats file
    t1_stats = PRIMARY_DIR / "paper_t1_corpus_stats.json"
    if t1_stats.is_file():
        shutil.copy2(t1_stats, PRIMARY_DIR / "primary_corpus_stats.json")
    print(
        f"primary: promoted T1 -> {dst_chunks.name} + {dst_faiss.name} "
        f"({_count_lines(dst_chunks)} chunks)",
        flush=True,
    )


def build_gold(*, force: bool) -> None:
    chunks = GOLD_DIR / "chunks.jsonl"
    faiss_p = GOLD_DIR / "index.faiss"
    if not force and verify_pair_quiet(chunks, faiss_p):
        print("gold: already built — skip", flush=True)
        return
    GOLD_DIR.mkdir(parents=True, exist_ok=True)
    _run(
        [
            sys.executable,
            "eval_benchmarks.py",
            "--build_gold_index",
            str(GOLD_DIR),
        ]
    )


def verify_pair_quiet(chunks_path: Path, faiss_path: Path) -> bool:
    ok, _ = _verify_pair("x", chunks_path, faiss_path)
    return ok


def main() -> None:
    p = argparse.ArgumentParser(description="Build or verify all RAG indexes")
    p.add_argument(
        "--rebuild",
        nargs="*",
        choices=["primary", "paper", "paper_t1", "gold", "promote_t1", "all"],
        help="Rebuild selected indexes (default: verify only)",
    )
    args = p.parse_args()
    targets = set(args.rebuild or [])

    if not targets:
        # paper_t1 is optional until first build — verify required set without failing on missing T1
        required_ok = True
        for label, cpath, ipath in (
            ("primary", PRIMARY_DIR / "chunks.jsonl", PRIMARY_DIR / "index.faiss"),
            ("paper_556", PRIMARY_DIR / "chunks_paper_556.jsonl", PRIMARY_DIR / "index_paper_556.faiss"),
            ("gold", GOLD_DIR / "chunks.jsonl", GOLD_DIR / "index.faiss"),
        ):
            good, msg = _verify_pair(label, cpath, ipath)
            print(msg, flush=True)
            required_ok = required_ok and good
        t1_ok, t1_msg = _verify_pair(
            "paper_t1",
            PRIMARY_DIR / "chunks_paper_t1.jsonl",
            PRIMARY_DIR / "index_paper_t1.faiss",
        )
        print(t1_msg + ("" if t1_ok else " (optional until --rebuild paper_t1)"), flush=True)
        if required_ok:
            print("\nRequired RAG indexes verified.", flush=True)
            print(f"  primary: {PRIMARY_DIR}", flush=True)
            print(f"  gold:    {GOLD_DIR}", flush=True)
            if not t1_ok:
                print("  tip: python build_all_rag_indexes.py --rebuild paper_t1", flush=True)
            return
        print("\nSome required indexes missing or invalid — rebuilding all.", flush=True)
        targets = {"all"}

    do_all = "all" in targets
    if do_all or "paper_t1" in targets:
        build_paper_t1(force=True)
    if do_all or "promote_t1" in targets or "primary" in targets:
        # Prefer T1 as primary when available (unbiased shared corpus for all models)
        t1_chunks = PRIMARY_DIR / "chunks_paper_t1.jsonl"
        t1_faiss = PRIMARY_DIR / "index_paper_t1.faiss"
        if t1_chunks.is_file() and t1_faiss.is_file():
            promote_t1_to_primary(force=True)
        elif do_all or "primary" in targets:
            build_primary(force=True)
    if do_all or "paper" in targets:
        build_paper(force=True)
    if do_all or "gold" in targets:
        build_gold(force=True)

    failed = False
    checks = []
    if do_all or "primary" in targets or "promote_t1" in targets:
        checks.append(("primary", PRIMARY_DIR / "chunks.jsonl", PRIMARY_DIR / "index.faiss"))
    if do_all or "paper" in targets:
        checks.append(("paper_556", PRIMARY_DIR / "chunks_paper_556.jsonl", PRIMARY_DIR / "index_paper_556.faiss"))
    if do_all or "paper_t1" in targets:
        checks.append(("paper_t1", PRIMARY_DIR / "chunks_paper_t1.jsonl", PRIMARY_DIR / "index_paper_t1.faiss"))
    if do_all or "gold" in targets:
        checks.append(("gold", GOLD_DIR / "chunks.jsonl", GOLD_DIR / "index.faiss"))
    for label, cpath, ipath in checks:
        good, msg = _verify_pair(label, cpath, ipath)
        print(msg, flush=True)
        if not good:
            failed = True
    if failed:
        sys.exit(1)
    print("\nRAG preprocessing complete.", flush=True)


if __name__ == "__main__":
    main()
