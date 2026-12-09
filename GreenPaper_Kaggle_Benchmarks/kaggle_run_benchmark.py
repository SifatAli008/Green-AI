"""
Kaggle notebook runner — call kaggle_go() from ONE cell (does not auto-run on import).

Example notebook cell:
    import sys
    sys.path.insert(0, "/kaggle/working/Green-AI/GreenPaper_Kaggle_Benchmarks")
    from kaggle_run_benchmark import kaggle_go
    kaggle_go("MediPhi", smoke=True)
"""
from __future__ import annotations

import gc
import logging
import os
import sys
from pathlib import Path
from typing import List, Optional

OUTPUT = Path("/kaggle/working/benchmark_results")


def _bench_dir() -> Path:
    for c in (
        Path("/kaggle/working/Green-AI/GreenPaper_Kaggle_Benchmarks"),
        Path("/kaggle/working/GreenPaper_Kaggle_Benchmarks"),
        Path.cwd(),
    ):
        if (c / "run_vast_l4_benchmarks.py").is_file():
            return c.resolve()
    raise FileNotFoundError(
        "Clone repo first:\n"
        "  !git clone https://github.com/SifatAli008/Green-AI.git /kaggle/working/Green-AI"
    )


def _find_rag() -> Path:
    kin = Path("/kaggle/input")
    if kin.is_dir():
        for ip in kin.rglob("index_paper_556.faiss"):
            cp = ip.parent / "chunks_paper_556.jsonl"
            if cp.is_file() and ip.stat().st_size > 64:
                return ip.parent.resolve()
        for ip in kin.rglob("index.faiss"):
            cp = ip.parent / "chunks.jsonl"
            if cp.is_file():
                return ip.parent.resolve()
    raise FileNotFoundError("Attach Kaggle dataset: sifatali008/rag-index")


def _hf_token() -> None:
    if os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        return
    try:
        from kaggle_secrets import UserSecretsClient

        os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as exc:
        print("WARNING: set HF_TOKEN secret:", exc)


def _pin_rag(rag: Path) -> None:
    if (rag / "index_paper_556.faiss").is_file():
        ip, cp = rag / "index_paper_556.faiss", rag / "chunks_paper_556.jsonl"
        os.environ["GP_RAG_PAPER_556"] = "1"
    else:
        ip, cp = rag / "index.faiss", rag / "chunks.jsonl"
    os.environ["RAG_INDEX_DIR"] = str(rag)
    os.environ["RAG_FAISS_INDEX"] = str(ip.resolve())
    os.environ["RAG_CHUNKS_JSONL"] = str(cp.resolve())
    print("RAG:", ip)
    print("     ", cp)


def _build_argv(
    bench: Path,
    model: str,
    rag: Path,
    *,
    smoke: bool,
    max_items: int,
    seed: int,
) -> List[str]:
    text = (bench / "run_vast_l4_benchmarks.py").read_text(encoding="utf-8", errors="replace")
    argv = [
        "run_vast_l4_benchmarks.py",
        "--models",
        model,
        "--datasets",
        "all",
        "--configs",
        "all",
        "--max_items",
        str(max_items),
        "--output_dir",
        str(OUTPUT),
        "--seed",
        str(seed),
        "--rag_index_dir",
        str(rag),
        "--exclude_models",
        "MedGemma4B",
    ]
    if smoke:
        argv.append("--smoke_test")
    for flag in ("--allow_non_l4", "--no_energy_reset", "--skip_hf_token_check"):
        if flag in text:
            argv.append(flag)
    return argv


def kaggle_go(
    model: str = "MediPhi",
    *,
    smoke: bool = True,
    max_items: int = 1000,
    seed: int = 42,
) -> int:
    """
    Run benchmark inside the notebook kernel (live output, no subprocess exit).
    Returns exit code 0 on success.
    """
    print("=" * 60)
    print(f"kaggle_go model={model!r} smoke={smoke}")
    print("=" * 60)

    bench = _bench_dir()
    rag = _find_rag()
    print("Bench:", bench)
    print("RAG dir:", rag)

    _hf_token()
    os.environ["USE_UNSLOTH"] = "1"
    os.environ.setdefault("RAG_TOP_K", "3")
    _pin_rag(rag)

    import torch

    if not torch.cuda.is_available():
        print("ERROR: GPU not enabled. Notebook Settings -> Accelerator -> GPU T4")
        return 1
    print("GPU:", torch.cuda.get_device_name(0))

    os.chdir(bench)
    if str(bench) not in sys.path:
        sys.path.insert(0, str(bench))

    OUTPUT.mkdir(parents=True, exist_ok=True)
    argv = _build_argv(bench, model, rag, smoke=smoke, max_items=max_items, seed=seed)
    print("argv:", " ".join(argv))
    print("-" * 60)

    # Stream logs to notebook
    logging.basicConfig(level=logging.INFO, force=True)

    old_argv = sys.argv[:]
    rc = 1
    try:
        sys.argv = argv
        from run_vast_l4_benchmarks import main

        try:
            rc = int(main())
        except SystemExit as exc:
            rc = int(exc.code) if exc.code is not None else 0
    except Exception as exc:
        print("ERROR:", type(exc).__name__, exc)
        import traceback

        traceback.print_exc()
        rc = 1
    finally:
        sys.argv = old_argv
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass

    print("-" * 60)
    print("Finished. exit code:", rc)
    csvs = sorted(OUTPUT.glob(f"{model}_*_predictions.csv"))
    print(f"CSV files ({len(csvs)}):")
    for p in csvs:
        print(" ", p.name)
    return rc
