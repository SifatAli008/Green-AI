#!/usr/bin/env python3
"""Kaggle one-model benchmark — import only, never paste this file into a cell."""
from __future__ import annotations

import gc
import os
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

KAGGLE_RAG_PRIMARY = "/kaggle/input/datasets/sifatali008/rag-index"
KAGGLE_RAG_GOLD = "/kaggle/input/datasets/sifatali008/rag-index-gold"
KAGGLE_OUTPUT = Path("/kaggle/working/benchmark_results")


def _script_dir() -> Path:
    try:
        return Path(__file__).resolve().parent
    except NameError:
        pass
    for cand in (
        Path.cwd(),
        Path("/kaggle/working/Green-AI/GreenPaper_Kaggle_Benchmarks"),
        Path("/kaggle/working/GreenPaper_Kaggle_Benchmarks"),
    ):
        if (cand / "run_vast_l4_benchmarks.py").is_file():
            return cand.resolve()
    return Path.cwd().resolve()


SCRIPT_DIR = _script_dir()


def _resolve_rag_dir(candidates: List[str]) -> Optional[str]:
    for raw in candidates:
        p = Path(raw)
        if not p.is_dir():
            continue
        for base in [p, *([x for x in p.iterdir() if x.is_dir()] if p.is_dir() else [])]:
            b = Path(base)
            if (b / "index.faiss").is_file() and (b / "chunks.jsonl").is_file():
                return str(b.resolve())
            if (b / "index_paper_556.faiss").is_file() and (b / "chunks_paper_556.jsonl").is_file():
                return str(b.resolve())
    return None


def preflight() -> None:
    """Print diagnostics; raise if environment is not ready."""
    print("=== Kaggle preflight ===")
    print("SCRIPT_DIR:", SCRIPT_DIR)
    print("run_vast_l4_benchmarks.py:", (SCRIPT_DIR / "run_vast_l4_benchmarks.py").is_file())
    print("eval_benchmarks.py:", (SCRIPT_DIR / "eval_benchmarks.py").is_file())
    print("HF_TOKEN set:", bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")))
    try:
        import torch

        print("CUDA:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
    except Exception as exc:
        print("torch:", exc)
    for label, path in [("RAG primary", KAGGLE_RAG_PRIMARY), ("RAG gold", KAGGLE_RAG_GOLD)]:
        print(f"{label}: {path} exists={Path(path).is_dir()}")
    rag = _resolve_rag_dir([KAGGLE_RAG_PRIMARY, "/kaggle/input/sifatali008/rag-index"])
    if not rag:
        raise FileNotFoundError(
            "Attach Kaggle dataset: sifatali008/rag-index "
            "(need index_paper_556.faiss + chunks_paper_556.jsonl or index.faiss + chunks.jsonl)"
        )
    print("RAG resolved:", rag)
    print("========================")


def setup_kaggle(output_dir: Optional[Path] = None) -> str:
    os.chdir(SCRIPT_DIR)
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))

    os.environ.setdefault("USE_UNSLOTH", "1")
    os.environ.setdefault("GP_RAG_PAPER_556", "1")
    os.environ.setdefault("RAG_TOP_K", "3")
    os.environ.setdefault("RAG_REPAIR_PROMPT", "1")
    os.environ.setdefault("RAG_CONTEXT_MAX_CHARS", "4500")

    primary = _resolve_rag_dir(
        [
            KAGGLE_RAG_PRIMARY,
            "/kaggle/input/sifatali008/rag-index",
            str(SCRIPT_DIR / "kaggle_working" / "rag_index"),
        ]
    )
    if not primary:
        raise FileNotFoundError("RAG primary not found — attach sifatali008/rag-index")

    from eval_benchmarks import _paper_rag_file_pair, _pin_rag_files

    pair = _paper_rag_file_pair(primary)
    if pair:
        ip, cp = pair
        _pin_rag_files(primary, ip, cp)
        print(f"RAG paper-556:\n  {ip}\n  {cp}")
    else:
        ip, cp = str(Path(primary) / "index.faiss"), str(Path(primary) / "chunks.jsonl")
        _pin_rag_files(primary, ip, cp)
        print(f"RAG corpus:\n  {ip}\n  {cp}")

    gold = _resolve_rag_dir([KAGGLE_RAG_GOLD, "/kaggle/input/sifatali008/rag-index-gold"])
    if gold:
        os.environ["GP_RAG_GOLD_DIR"] = gold
        print("RAG gold:", gold)

    out = output_dir or KAGGLE_OUTPUT
    out.mkdir(parents=True, exist_ok=True)
    print("Output:", out)
    return primary


def cleanup_gpu() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def run_one_model(
    model_short: str,
    *,
    max_items: int = 1000,
    smoke_test: bool = False,
    output_dir: Optional[Path] = None,
    seed: int = 42,
    require_unsloth: bool = False,
) -> int:
    """Run one model (6 jobs). Uses subprocess — safe in Kaggle notebooks."""
    preflight()
    rag_dir = setup_kaggle(output_dir=output_dir)
    cleanup_gpu()

    runner = SCRIPT_DIR / "run_vast_l4_benchmarks.py"
    if not runner.is_file():
        raise FileNotFoundError(f"Missing {runner} — clone repo or upload GreenPaper_Kaggle_Benchmarks")

    out = str(output_dir or KAGGLE_OUTPUT)
    cmd = [
        sys.executable,
        str(runner),
        "--models",
        model_short,
        "--datasets",
        "all",
        "--configs",
        "all",
        "--max_items",
        str(max_items),
        "--output_dir",
        out,
        "--seed",
        str(seed),
        "--rag_index_dir",
        rag_dir,
        "--exclude_models",
        "MedGemma4B",
        "--allow_non_l4",
    ]
    if smoke_test:
        cmd.append("--smoke_test")
    if require_unsloth:
        cmd.append("--require_unsloth")

    print("Running command:")
    print(" ", " ".join(cmd))
    env = os.environ.copy()
    proc = subprocess.run(cmd, env=env, cwd=str(SCRIPT_DIR))
    cleanup_gpu()
    print("Exit code:", proc.returncode)
    return int(proc.returncode)


# Notebook helper — call this from a cell
def kaggle_smoke(model: str = "MediPhi") -> int:
    return run_one_model(model, smoke_test=True, require_unsloth=False)


def kaggle_full(model: str = "MediPhi", max_items: int = 1000) -> int:
    return run_one_model(model, max_items=max_items, smoke_test=False, require_unsloth=False)
