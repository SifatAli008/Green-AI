"""
Kaggle Unsloth single-model benchmark — drop-in replacement for custom emoji scripts.

Fixes:
  - MedQA 0 items (uses eval_benchmarks._load_items with sent1/sent2/ending* mapping)
  - max_new_tokens vs max_length warning (real_model_runner.generate_response)

Notebook cell:
    exec(open("/kaggle/working/Green-AI/GreenPaper_Kaggle_Benchmarks/kaggle_unsloth_benchmark.py").read())
    run("MediPhi", smoke=True)
"""
from __future__ import annotations

import gc
import logging
import os
import sys
from pathlib import Path


def _bench() -> Path:
    for c in (
        Path("/kaggle/working/Green-AI/GreenPaper_Kaggle_Benchmarks"),
        Path.cwd(),
    ):
        if (c / "eval_benchmarks.py").is_file():
            return c.resolve()
    raise FileNotFoundError("Clone Green-AI repo first")


def _setup_env(bench: Path) -> Path:
    os.chdir(bench)
    if str(bench) not in sys.path:
        sys.path.insert(0, str(bench))
    try:
        from kaggle_secrets import UserSecretsClient

        os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        pass
    os.environ.setdefault("USE_UNSLOTH", "1")
    os.environ.setdefault("GP_RAG_PAPER_556", "1")
    os.environ.setdefault("MCQ_MAX_NEW_TOKENS", "32")

    rag = None
    kin = Path("/kaggle/input")
    if kin.is_dir():
        for ip in kin.rglob("index_paper_556.faiss"):
            if (ip.parent / "chunks_paper_556.jsonl").is_file():
                rag = ip.parent
                break
        if rag is None:
            for ip in kin.rglob("index.faiss"):
                if (ip.parent / "chunks.jsonl").is_file():
                    rag = ip.parent
                    break
    if rag is None:
        raise FileNotFoundError("Attach sifatali008/rag-index")

    from eval_benchmarks import _paper_rag_file_pair, _pin_rag_files

    pair = _paper_rag_file_pair(str(rag))
    if pair:
        _pin_rag_files(str(rag), pair[0], pair[1])
    else:
        _pin_rag_files(str(rag), str(rag / "index.faiss"), str(rag / "chunks.jsonl"))
    return rag


def run(model: str = "MediPhi", *, smoke: bool = True, max_items: int = 1000) -> int:
    print("=" * 72)
    print(f"Benchmark: {model} | smoke={smoke}")
    print("=" * 72)

    bench = _bench()
    rag = _setup_env(bench)

    import torch

    if not torch.cuda.is_available():
        print("ERROR: enable GPU T4 in notebook settings")
        return 1
    print("GPU:", torch.cuda.get_device_name(0))

    # Preflight MedQA load (catches 0-item bug early)
    from eval_benchmarks import _load_items

    medqa = _load_items("medqa", "", 5, 42)
    print(f"MedQA preflight: {len(medqa)} items (first load check)")
    if not medqa:
        print("ERROR: MedQA returned 0 items — update eval_benchmarks.py from repo")

    out = Path("/kaggle/working/benchmark_results")
    out.mkdir(parents=True, exist_ok=True)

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
        str(out),
        "--seed",
        "42",
        "--rag_index_dir",
        str(rag),
        "--exclude_models",
        "MedGemma4B",
    ]
    txt = (bench / "run_vast_l4_benchmarks.py").read_text(encoding="utf-8", errors="replace")
    if smoke:
        argv.append("--smoke_test")
    for flag in ("--allow_non_l4", "--no_energy_reset"):
        if flag in txt:
            argv.append(flag)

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
            torch.cuda.empty_cache()
        except Exception:
            pass

    print("Exit:", rc)
    for p in sorted(out.glob(f"{model}_*.csv")):
        print(" ", p.name)
    return rc
