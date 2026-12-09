#!/usr/bin/env python3
"""
Kaggle n=100 pilot — Unsloth 4-bit · T1 corpus (~5500 chunks) · research 15 models.

Default grid (runnable today):
  15 models × 4 datasets (medqa, pubmedqa, mmlu_med, medmcqa) × NoRAG/RAG × n=100
  = 120 jobs · 12,000 generations

CareQA / Medbullets / MedQuAD are NOT included until wired as eval benchmarks.

──────────────────────────────────────────────────────────────────────────────
Kaggle notebook (recommended)

Cell 1 — deps (then Restart Session)::

    import os
    os.environ["HF_DATASETS_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["TQDM_DISABLE"] = "1"
    os.environ["WANDB_DISABLED"] = "true"
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    !pip install -q 'numpy>=1.26.4,<2.1' 'scipy>=1.11.4,<1.15' 'pandas>=2.0,<3.0' \\
      'datasets>=2.14' pyarrow --force-reinstall
    !pip install -q 'transformers>=4.43.0,<5' 'huggingface-hub>=0.23.0' 'accelerate>=0.26.0' \\
      'sentence-transformers>=2.2.2' 'safetensors>=0.4.0' faiss-cpu 'bitsandbytes>=0.46.1' \\
      rouge-score sacrebleu nltk pynvml tqdm
    !pip install -q -U unsloth xformers
    # Kernel → Restart Session

Cell 2 — run smoke (1 model, n=10)::

    import sys
    sys.path.insert(0, "/kaggle/working/Green-AI/GreenPaper_Kaggle_Benchmarks")
    # or: sys.path.insert(0, "/kaggle/working/GreenPaper_Kaggle_Benchmarks")
    from kaggle_n100_t1_pilot import kaggle_go
    kaggle_go(models="MediPhi", smoke=True)

Cell 3 — n=100 for one model, then expand::

    kaggle_go(models="MediPhi", max_items=100)
    # all 15:
    # kaggle_go(models="all", max_items=100)

Attach datasets:
  - updated rag-index with chunks_paper_t1.jsonl + index_paper_t1.faiss
    (or promoted chunks.jsonl + index.faiss = 5500)
  - optional rag-index-gold
Secrets: HF_TOKEN
──────────────────────────────────────────────────────────────────────────────
"""
from __future__ import annotations

import gc
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Union

OUTPUT = Path("/kaggle/working/n100_t1_pilot")


def _bench_dir() -> Path:
    for c in (
        Path("/kaggle/working/Green-AI/GreenPaper_Kaggle_Benchmarks"),
        Path("/kaggle/working/GreenPaper_Kaggle_Benchmarks"),
        Path(__file__).resolve().parent if "__file__" in dir() else Path.cwd(),
        Path.cwd(),
    ):
        try:
            p = c.resolve()
        except OSError:
            continue
        if (p / "run_vast_l4_benchmarks.py").is_file():
            return p
    raise FileNotFoundError(
        "Clone / upload GreenPaper_Kaggle_Benchmarks first:\n"
        "  !git clone https://github.com/SifatAli008/Green-AI.git /kaggle/working/Green-AI"
    )


def _find_rag() -> Path:
    kin = Path("/kaggle/input")
    if kin.is_dir():
        # Prefer T1 sidecars
        for ip in kin.rglob("index_paper_t1.faiss"):
            if (ip.parent / "chunks_paper_t1.jsonl").is_file() and ip.stat().st_size > 64:
                return ip.parent.resolve()
        for ip in kin.rglob("index.faiss"):
            if (ip.parent / "chunks.jsonl").is_file() and ip.stat().st_size > 64:
                return ip.parent.resolve()
        for ip in kin.rglob("index_paper_556.faiss"):
            if (ip.parent / "chunks_paper_556.jsonl").is_file():
                return ip.parent.resolve()
    local = _bench_dir() / "kaggle_working" / "rag_index"
    if (local / "index_paper_t1.faiss").is_file() or (local / "index.faiss").is_file():
        return local.resolve()
    raise FileNotFoundError(
        "Attach updated rag-index (T1: chunks_paper_t1.jsonl + index_paper_t1.faiss, "
        "or promoted chunks.jsonl + index.faiss)."
    )


def _hf_token() -> None:
    if os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        return
    try:
        from kaggle_secrets import UserSecretsClient

        tok = UserSecretsClient().get_secret("HF_TOKEN")
        os.environ["HF_TOKEN"] = tok
        os.environ["HUGGING_FACE_HUB_TOKEN"] = tok
    except Exception as exc:
        print("WARNING: set HF_TOKEN secret:", exc)


def _ensure_unsloth(*, install: bool = True) -> bool:
    """Return True if Unsloth FastLanguageModel is importable."""
    try:
        from unsloth import FastLanguageModel  # noqa: F401

        print("Unsloth OK — quantization backend: unsloth_4bit")
        return True
    except Exception as first:
        print(f"Unsloth not ready ({first})")
        if not install:
            return False
        print("Installing unsloth + xformers + accelerate ...")
        cmd = [sys.executable, "-m", "pip", "install", "-q", "-U", "unsloth", "xformers", "accelerate"]
        subprocess.run(cmd, check=False)
        try:
            from unsloth import FastLanguageModel  # noqa: F401

            print("Unsloth OK after install")
            return True
        except Exception as second:
            print(f"Unsloth still unavailable: {second}")
            print("Will fall back to bitsandbytes unless require_unsloth=True")
            return False


def _setup_env(*, install_unsloth: bool = True) -> Path:
    bench = _bench_dir()
    os.chdir(bench)
    if str(bench) not in sys.path:
        sys.path.insert(0, str(bench))

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("WANDB_DISABLED", "true")
    os.environ.setdefault("WANDB_MODE", "disabled")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("HF_DATASETS_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TQDM_DISABLE", "1")
    os.environ.setdefault("GP_BENCH_TQDM", "1")
    os.environ.setdefault("RAG_TOP_K", "3")
    os.environ.setdefault("RAG_REPAIR_PROMPT", "1")
    os.environ.setdefault("RAG_CONTEXT_MAX_CHARS", "4500")
    os.environ.setdefault("MCQ_MAX_NEW_TOKENS", "32")

    # Unsloth 4-bit quantization (primary path via run_vast_l4_benchmarks)
    os.environ["USE_UNSLOTH"] = "1"
    os.environ["GP_CORPUS"] = "paper_t1"
    os.environ.pop("GP_RAG_PAPER_556", None)

    _hf_token()
    _ensure_unsloth(install=install_unsloth)

    rag = _find_rag()
    print("RAG dir:", rag)
    t1 = (rag / "chunks_paper_t1.jsonl").is_file() and (rag / "index_paper_t1.faiss").is_file()
    print("T1 sidecars:", t1, "| primary:", (rag / "chunks.jsonl").is_file())
    return rag


def kaggle_go(
    models: Union[str, List[str]] = "MediPhi",
    *,
    max_items: int = 100,
    smoke: bool = False,
    seed: int = 42,
    datasets: str = "n100",
    require_unsloth: bool = True,
    install_unsloth: bool = True,
    force: bool = False,
    output_dir: Optional[Path] = None,
) -> int:
    """
    Run n=100 (or smoke) T1 pilot with Unsloth 4-bit.

    Parameters
    ----------
    models : str or list
        Short name(s), e.g. ``\"MediPhi\"``, ``\"MediPhi,Meerkat7B\"``, or ``\"all\"`` (15).
    max_items : int
        Per dataset × config (use 100 for pilot).
    smoke : bool
        If True, ~10 items split / smoke output dir.
    datasets : str
        ``\"n100\"`` = medqa,pubmedqa,mmlu_med,medmcqa
    require_unsloth : bool
        Fail if Unsloth cannot load (no silent bitsandbytes fallback).
    """
    print("=" * 72)
    print("Kaggle n=100 T1 pilot | Unsloth 4-bit | corpus=paper_t1")
    print("=" * 72)

    rag = _setup_env(install_unsloth=install_unsloth)
    bench = _bench_dir()
    out = Path(output_dir or OUTPUT)
    out.mkdir(parents=True, exist_ok=True)

    try:
        import torch

        if not torch.cuda.is_available():
            print("ERROR: enable GPU (T4) in notebook settings")
            return 1
        print("GPU:", torch.cuda.get_device_name(0))
    except Exception as exc:
        print("torch error:", exc)
        return 1

    if isinstance(models, (list, tuple)):
        models_arg = ",".join(models)
    else:
        models_arg = str(models).strip() or "MediPhi"

    argv = [
        "run_vast_l4_benchmarks.py",
        "--model_set",
        "research15",
        "--models",
        models_arg,
        "--datasets",
        datasets,
        "--configs",
        "all",
        "--max_items",
        str(int(max_items)),
        "--max_items_per_config",
        "--max_items_per_dataset",
        "--output_dir",
        str(out),
        "--seed",
        str(int(seed)),
        "--rag_index_dir",
        str(rag),
        "--rag_corpus",
        "paper_t1",
        "--allow_non_l4",
        "--no_energy_reset",
        "--install_unsloth" if install_unsloth else "",
    ]
    argv = [a for a in argv if a]

    if require_unsloth:
        argv.append("--require_unsloth")
    if smoke:
        argv.append("--smoke_test")
    if force:
        argv.append("--force")

    print("Command:")
    print(" ", " ".join(argv))
    logging.basicConfig(level=logging.INFO, force=True)
    old = sys.argv[:]
    try:
        sys.argv = argv
        from run_vast_l4_benchmarks import main

        try:
            rc = int(main())
        except SystemExit as e:
            rc = int(e.code or 0)
    finally:
        sys.argv = old
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    print("Exit:", rc)
    print("Results:", out)
    for p in sorted(out.glob("*_predictions.csv"))[:20]:
        print(" ", p.name)
    return rc


def kaggle_smoke(model: str = "MediPhi") -> int:
    """Cheap Unsloth preflight (~10 items)."""
    return kaggle_go(models=model, smoke=True, require_unsloth=True)


def kaggle_n100(model: str = "MediPhi", max_items: int = 100) -> int:
    """n=100 per dataset × NoRAG/RAG for one (or comma-separated) model(s)."""
    return kaggle_go(models=model, max_items=max_items, smoke=False, require_unsloth=True)


if __name__ == "__main__":
    # CLI: python kaggle_n100_t1_pilot.py MediPhi
    #      python kaggle_n100_t1_pilot.py all --smoke
    import argparse

    p = argparse.ArgumentParser(description="Kaggle n=100 T1 pilot with Unsloth 4-bit")
    p.add_argument("models", nargs="?", default="MediPhi")
    p.add_argument("--max_items", type=int, default=100)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--no_require_unsloth", action="store_true")
    p.add_argument("--datasets", default="n100")
    args = p.parse_args()
    raise SystemExit(
        kaggle_go(
            models=args.models,
            max_items=args.max_items,
            smoke=args.smoke,
            datasets=args.datasets,
            require_unsloth=not args.no_require_unsloth,
        )
    )
