#!/usr/bin/env python3
"""
Kaggle standalone one-model benchmark (paste or exec in a notebook cell).

Kaggle datasets to attach (Settings -> Add Data, then Restart Session):
  - fahim220/rag-index
      /kaggle/input/datasets/fahim220/rag-index/index_paper_556.faiss
      /kaggle/input/datasets/fahim220/rag-index/chunks_paper_556.jsonl  (primary MCQ fallback)
      /kaggle/input/datasets/fahim220/rag-index/index.faiss
      /kaggle/input/datasets/fahim220/rag-index/chunks.jsonl            (25k corpus, optional)
  - fahim220/rag-index-gold
      /kaggle/input/datasets/fahim220/rag-index-gold/index.faiss
      /kaggle/input/datasets/fahim220/rag-index-gold/chunks.jsonl
      /kaggle/input/datasets/fahim220/rag-index-gold/pubmedqa_gold_manifest.json

Benchmark modes:
  - RUN_RETRIEVAL_ONLY=1 (default): Recall@K + MRR only — no LLM, no generation.
    Default ks: 1,3,5,10,15,25,50,75,100 (RETRIEVAL_TOP_K auto = max ks).
    Default n: PubMedQA=5000, MedQA=0, MMLU=0 (gold-index Recall@K focus).
  - Otherwise: accuracy / power / hardware / faithfulness as configured
    (default 34 MedQA + 33 PubMedQA + 33 MMLU-Med).

Override: PUBMEDQA_MAX_ITEMS / MEDQA_MAX_ITEMS / MMLU_MAX_ITEMS / BENCHMARK_MAX_ITEMS.
Note: pqa_labeled has 1000 rows; for n>1000 the loader also pulls pqa_artificial.
Gold Recall@K is only scored when ``pubmedqa_<pubid>`` exists in rag-index-gold.
PubMedQA gold Recall@K needs fahim220/rag-index-gold.
RAG: fahim220/rag-index + fahim220/rag-index-gold.

Kaggle notebook tips:
  - Session -> Restart Session before each full run (especially after a CUDA crash).
  - Paste and run this entire file in ONE cell.
  - First cell optional: !pip install -q faiss-cpu sentence-transformers datasets
  - Retrieval-only skips Unsloth (fast). Full LLM runs still need Unsloth.
  - If wandb import errors persist, run once in a prior cell: !pip uninstall -y wandb
"""
from __future__ import annotations

import os

# Pin one GPU before CUDA init (2x T4 notebooks otherwise spike latency)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
# Quiet Transformers 5.x lazy-import deprecation spam (MedGemma/Gemma3 image modules)
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
# TRL (via Unsloth) probes wandb; Kaggle's wandb often circular-imports with torch
os.environ.setdefault("WANDB_DISABLED", "true")
os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("WANDB_SILENT", "true")

# Retrieval-only mode: Recall@K + MRR (no LLM). Default ON for this request.
RUN_RETRIEVAL_ONLY = os.environ.get("RUN_RETRIEVAL_ONLY", "1").strip().lower() not in (
    "0",
    "false",
    "no",
)

import gc
import json
import logging
import random
import re
import sys
import time
import types
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


def _stub_wandb_for_unsloth() -> None:
    """
    Unsloth → TRL → transformers calls is_wandb_available(), which imports wandb.
    On Kaggle that import often fails (circular import / broken install). Stub it out.
    """
    for key in list(sys.modules):
        if key == "wandb" or key.startswith("wandb."):
            del sys.modules[key]

    wandb = types.ModuleType("wandb")
    wandb.__version__ = "0.0.0"

    data_types = types.ModuleType("wandb.data_types")
    data_types.Graph = type("Graph", (), {})
    wandb.data_types = data_types

    integration = types.ModuleType("wandb.integration")
    integration_torch = types.ModuleType("wandb.integration.torch")
    wandb_torch = types.ModuleType("wandb.integration.torch.wandb_torch")
    wandb_torch.TorchGraph = type("TorchGraph", (data_types.Graph,), {})
    integration_torch.wandb_torch = wandb_torch
    integration.torch = integration_torch
    wandb.integration = integration

    sdk = types.ModuleType("wandb.sdk")
    wandb.sdk = sdk
    wandb.init = lambda *args, **kwargs: None
    wandb.login = lambda *args, **kwargs: None
    wandb.run = None

    sys.modules["wandb"] = wandb
    sys.modules["wandb.data_types"] = data_types
    sys.modules["wandb.integration"] = integration
    sys.modules["wandb.integration.torch"] = integration_torch
    sys.modules["wandb.integration.torch.wandb_torch"] = wandb_torch
    sys.modules["wandb.sdk"] = sdk


def _prepare_kaggle_imports() -> None:
    """Avoid TRL/Unsloth crashing on Kaggle's broken wandb package."""
    import importlib.util
    import subprocess

    for key in list(sys.modules):
        if key == "wandb" or key.startswith("wandb."):
            del sys.modules[key]

    if importlib.util.find_spec("wandb") is not None:
        try:
            subprocess.run(
                [sys.executable, "-m", "pip", "uninstall", "-y", "wandb"],
                check=False,
                capture_output=True,
                timeout=120,
            )
        except Exception:
            pass
        for key in list(sys.modules):
            if key == "wandb" or key.startswith("wandb."):
                del sys.modules[key]

    if importlib.util.find_spec("wandb") is not None:
        _stub_wandb_for_unsloth()


_prepare_kaggle_imports()

warnings.filterwarnings("ignore")
warnings.filterwarnings("ignore", message=".*is_flash_linear_attention_available.*")
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("transformers.generation.utils").setLevel(logging.ERROR)
logging.getLogger("transformers.generation.configuration_utils").setLevel(logging.ERROR)


def _ensure_pip() -> None:
    """Install missing packages (Kaggle notebooks often lack faiss)."""
    import importlib.util
    import subprocess

    need: List[str] = []
    if importlib.util.find_spec("faiss") is None:
        need.append("faiss-cpu")
    if importlib.util.find_spec("sentence_transformers") is None:
        need.append("sentence-transformers")
    if importlib.util.find_spec("datasets") is None:
        need.append("datasets")
    if not need:
        return
    print(f"Installing missing packages: {need}", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *need])


_ensure_pip()

# Heavy LLM stack only when not doing retrieval-only metrics
FastLanguageModel = None  # type: ignore
try:
    import torch  # noqa: E402
except Exception:
    torch = None  # type: ignore

if not RUN_RETRIEVAL_ONLY:
    from unsloth import FastLanguageModel  # noqa: E402
    import torch  # noqa: E402

from datasets import load_dataset  # noqa: E402
import faiss  # noqa: E402

# ──────────────────────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────────────────────
MODEL_ID = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
MAX_SEQ_LEN = 2048
MCQ_MAX_NEW_TOKENS = 32
PUBMEDQA_MAX_NEW_TOKENS = 40
USE_RAG = True
# paper_556 = 556-chunk paper corpus; full = index.faiss + chunks.jsonl (25k)
RAG_PRIMARY_VARIANT = os.environ.get("RAG_PRIMARY_VARIANT", "paper_556").strip().lower()
STRICT_KAGGLE_RAG = os.environ.get("STRICT_KAGGLE_RAG", "1").strip().lower() not in ("0", "false", "no")
OUTPUT_DIR = "/kaggle/working/results"
# Power/hardware off by default in retrieval-only mode
_DEFAULT_POWER = "0" if RUN_RETRIEVAL_ONLY else "1"
MEASURE_POWER = os.environ.get("MEASURE_POWER", _DEFAULT_POWER).strip().lower() not in ("0", "false", "no")
MEASURE_HARDWARE = os.environ.get("MEASURE_HARDWARE", _DEFAULT_POWER).strip().lower() not in ("0", "false", "no")
RUN_FAITHFULNESS = os.environ.get("RUN_FAITHFULNESS", "0").strip().lower() not in ("0", "false", "no")
FAITHFULNESS_RAG_ONLY = os.environ.get("FAITHFULNESS_RAG_ONLY", "0").strip().lower() not in ("0", "false", "no")
FAITHFULNESS_MAX_CTX_CHARS = int(os.environ.get("FAITHFULNESS_MAX_CTX_CHARS", "4500"))
FAITHFULNESS_MAX_NEW_TOKENS = int(os.environ.get("FAITHFULNESS_MAX_NEW_TOKENS", "96"))
RETRIEVAL_KS = tuple(
    int(x)
    for x in os.environ.get("RETRIEVAL_KS", "1,3,5,10,15,25,50,75,100").split(",")
    if x.strip().isdigit()
) or (1, 3, 5, 10, 15, 25, 50, 75, 100)
# Must be >= max(RETRIEVAL_KS) or R@75/R@100 stay truncated.
_DEFAULT_TOP_K = "100" if RUN_RETRIEVAL_ONLY else "10"
RETRIEVAL_TOP_K = int(os.environ.get("RETRIEVAL_TOP_K", _DEFAULT_TOP_K))
if RETRIEVAL_KS:
    RETRIEVAL_TOP_K = max(RETRIEVAL_TOP_K, max(RETRIEVAL_KS))

KAGGLE_RAG_PRIMARY = "/kaggle/input/datasets/fahim220/rag-index"
KAGGLE_RAG_GOLD = "/kaggle/input/datasets/fahim220/rag-index-gold"

# Exact Kaggle mount paths (do not search elsewhere when STRICT_KAGGLE_RAG=1)
KAGGLE_RAG_PRIMARY_FILES = {
    "index_paper_556": os.path.join(KAGGLE_RAG_PRIMARY, "index_paper_556.faiss"),
    "chunks_paper_556": os.path.join(KAGGLE_RAG_PRIMARY, "chunks_paper_556.jsonl"),
    "index_full": os.path.join(KAGGLE_RAG_PRIMARY, "index.faiss"),
    "chunks_full": os.path.join(KAGGLE_RAG_PRIMARY, "chunks.jsonl"),
    "paper_corpus_stats": os.path.join(KAGGLE_RAG_PRIMARY, "paper_corpus_stats.json"),
    "paper_source_manifest": os.path.join(KAGGLE_RAG_PRIMARY, "paper_source_manifest.jsonl"),
}
KAGGLE_RAG_GOLD_FILES = {
    "index": os.path.join(KAGGLE_RAG_GOLD, "index.faiss"),
    "chunks": os.path.join(KAGGLE_RAG_GOLD, "chunks.jsonl"),
    "manifest": os.path.join(KAGGLE_RAG_GOLD, "pubmedqa_gold_manifest.json"),
}

PINNED_RAG_PRIMARY = {
    "index": KAGGLE_RAG_PRIMARY_FILES["index_paper_556"],
    "chunks": KAGGLE_RAG_PRIMARY_FILES["chunks_paper_556"],
    "index_fallback": KAGGLE_RAG_PRIMARY_FILES["index_full"],
    "chunks_fallback": KAGGLE_RAG_PRIMARY_FILES["chunks_full"],
}
PINNED_RAG_GOLD = dict(KAGGLE_RAG_GOLD_FILES)

RAG_WORK_DIR = "/kaggle/working/rag_index"
RAG_GOLD_WORK_DIR = "/kaggle/working/rag_index_gold"
RAG_DOWNLOAD_DIR = "/kaggle/working/rag_download"
DATASET_CACHE_DIR = "/kaggle/working/benchmark_datasets"
SUBSET_SEED = 42

# HF splits (override with env: MMLU_MED_SPLIT=test|validation|dev)
MMLU_MED_SPLIT = os.environ.get("MMLU_MED_SPLIT", "test").strip().lower()
PUBMEDQA_HOLDOUT_FRAC = float(os.environ.get("PUBMEDQA_HOLDOUT_FRAC", "0.2"))
PUBMEDQA_HOLDOUT_SEED = int(os.environ.get("PUBMEDQA_HOLDOUT_SEED", "42"))

# Items per dataset.
# Retrieval-only default: PubMedQA n=5000 (gold Recall@K), skip MedQA/MMLU.
# Full LLM default: 34+33+33 = 100 eval items.
# Override: BENCHMARK_MAX_ITEMS=N or PUBMEDQA_MAX_ITEMS / MEDQA_MAX_ITEMS / MMLU_MAX_ITEMS.
_BENCHMARK_MAX_ITEMS = int(os.environ.get("BENCHMARK_MAX_ITEMS", "0") or "0")
if _BENCHMARK_MAX_ITEMS > 0:
    DATASET_MAX_ITEMS = {
        "medqa": _BENCHMARK_MAX_ITEMS,
        "pubmedqa": _BENCHMARK_MAX_ITEMS,
        "mmlu_med": _BENCHMARK_MAX_ITEMS,
    }
elif RUN_RETRIEVAL_ONLY:
    DATASET_MAX_ITEMS = {
        "medqa": int(os.environ.get("MEDQA_MAX_ITEMS", "0")),
        "pubmedqa": int(os.environ.get("PUBMEDQA_MAX_ITEMS", "5000")),
        "mmlu_med": int(os.environ.get("MMLU_MAX_ITEMS", "0")),
    }
else:
    DATASET_MAX_ITEMS = {
        "medqa": int(os.environ.get("MEDQA_MAX_ITEMS", "34")),
        "pubmedqa": int(os.environ.get("PUBMEDQA_MAX_ITEMS", "33")),
        "mmlu_med": int(os.environ.get("MMLU_MAX_ITEMS", "33")),
    }

# JSONL filenames (Kaggle input or cache)
_DATASET_JSONL_NAMES = {
    "medqa": ("medqa_usmle.jsonl", "medqa.jsonl"),
    "pubmedqa": ("pubmedqa_pqa_labeled.jsonl", "pubmedqa.jsonl"),
    "mmlu_med": ("mmlu_med.jsonl",),
}

RAG_CANDIDATES = [
    KAGGLE_RAG_PRIMARY,
    KAGGLE_RAG_GOLD,
]
if not STRICT_KAGGLE_RAG:
    RAG_CANDIDATES = [
        os.environ.get("RAG_INDEX_DIR", "").strip(),
        KAGGLE_RAG_PRIMARY,
        KAGGLE_RAG_GOLD,
        "/kaggle/input/fahim220/rag-index",
        RAG_DOWNLOAD_DIR,
        RAG_WORK_DIR,
        RAG_GOLD_WORK_DIR,
        "/kaggle/working/Green-AI/GreenPaper_Kaggle_Benchmarks/kaggle_working/rag_index",
    ]

_MMLU_SUBJECTS = (
    "anatomy",
    "clinical_knowledge",
    "college_medicine",
    "medical_genetics",
    "professional_medicine",
    "virology",
)
_MCQ_TAIL = (
    "Evaluate all four options (A, B, C, and D) equally before deciding.\n"
    "Reply with only the single letter of the best option.\n\n"
    "Final answer letter:"
)

def _script_dir() -> Path:
    """Notebook-safe: __file__ is undefined when pasted into a Kaggle cell."""
    try:
        return Path(__file__).resolve().parent
    except NameError:
        pass
    for cand in (
        Path("/kaggle/working/Green-AI/GreenPaper_Kaggle_Benchmarks"),
        Path("/kaggle/working/Green-AI/GreenPaper_Kaggle_Benchmarks"),
        Path.cwd(),
    ):
        if cand.is_dir():
            return cand.resolve()
    return Path.cwd().resolve()

# ──────────────────────────────────────────────────────────────
# RAG
# ──────────────────────────────────────────────────────────────
RAG_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REQUIRE_RAG = True
AUTO_DOWNLOAD_RAG = False  # use pinned /kaggle/input paths; set True only if input empty

KAGGLE_RAG_DATASET_SLUGS = ("fahim220/rag-index",)

_rag_init_done = False
_rag_embedder = None
# Primary corpus (paper-556 / 25k) — MedQA, MMLU, default PubMedQA gen
_rag_index = None
_rag_chunks: List[Dict[str, Any]] = []
_rag_index_path: Optional[str] = None
_rag_chunks_path: Optional[str] = None
# Gold corpus — PubMedQA retrieval
_rag_gold_index = None
_rag_gold_chunks: List[Dict[str, Any]] = []
_rag_gold_ready = False
_rag_gold_datasets: Set[str] = set()


def _gold_source_prefix(dataset_name: str) -> Optional[str]:
    return {
        "pubmedqa": "pubmedqa_",
        "medqa": "medqa_",
        "mmlu_med": "mmlu_med_",
    }.get(dataset_name)


def _detect_gold_datasets(chunks: List[Dict[str, Any]]) -> Set[str]:
    found: Set[str] = set()
    for c in chunks:
        ds = str(c.get("dataset") or "").strip()
        if ds in {"pubmedqa", "medqa", "mmlu_med"}:
            found.add(ds)
            continue
        src = str(c.get("source") or "")
        if src.startswith("pubmedqa_"):
            found.add("pubmedqa")
        elif src.startswith("medqa_"):
            found.add("medqa")
        elif src.startswith("mmlu_med_"):
            found.add("mmlu_med")
    return found


def _norm_path(p: str) -> str:
    return p.replace("\\", "/").lower()

def _is_gold_rag_path_str(path: str) -> bool:
    low = _norm_path(path)
    return "rag-index-gold" in low or "rag_index_gold" in low

def _file_ok(path: str, *, min_bytes: int = 65) -> bool:
    try:
        return os.path.isfile(path) and os.path.getsize(path) >= min_bytes
    except OSError:
        return False

def _pinned_primary_pair() -> Optional[Tuple[str, str]]:
    """Pinned fahim220/rag-index (paper_556 default, or full 25k corpus)."""
    p = PINNED_RAG_PRIMARY
    use_paper = RAG_PRIMARY_VARIANT in ("paper_556", "paper", "556", "")
    if use_paper and _file_ok(p["index"]) and os.path.isfile(p["chunks"]):
        return p["index"], p["chunks"]
    if _file_ok(p["index_fallback"]) and os.path.isfile(p["chunks_fallback"]):
        return p["index_fallback"], p["chunks_fallback"]
    if not use_paper and _file_ok(p["index"]) and os.path.isfile(p["chunks"]):
        return p["index"], p["chunks"]
    return None

def _pinned_gold_pair() -> Optional[Tuple[str, str]]:
    """Pinned fahim220/rag-index-gold mount."""
    g = PINNED_RAG_GOLD
    if _file_ok(g["index"]) and os.path.isfile(g["chunks"]):
        return g["index"], g["chunks"]
    return None

def _pair_in_dir(root: str) -> Optional[Tuple[str, str]]:
    """Return (index.faiss, chunks.jsonl) paths if both exist under root."""
    if not root:
        return None
    if root == KAGGLE_RAG_PRIMARY or _norm_path(root).endswith("/rag-index"):
        return _pinned_primary_pair()
    if root == KAGGLE_RAG_GOLD or "rag-index-gold" in _norm_path(root):
        return _pinned_gold_pair()
    if _is_gold_rag_path_str(root):
        order = (("index.faiss", "chunks.jsonl"),)
    else:
        order = (
            ("index_paper_556.faiss", "chunks_paper_556.jsonl"),
            ("index.faiss", "chunks.jsonl"),
        )
        if RAG_PRIMARY_VARIANT in ("full", "25k", "chunks"):
            order = (("index.faiss", "chunks.jsonl"), ("index_paper_556.faiss", "chunks_paper_556.jsonl"))
    for idx_name, chunk_name in order:
        ip = os.path.join(root, idx_name)
        cp = os.path.join(root, chunk_name)
        if _file_ok(ip) and os.path.isfile(cp):
            return ip, cp
    return None

def _iter_faiss_paths() -> List[str]:
    """Walk /kaggle/input with followlinks (Path.rglob misses some Kaggle mounts)."""
    out: List[str] = []
    for root_base in ("/kaggle/input", "/kaggle/working"):
        if not os.path.isdir(root_base):
            continue
        for root, _dirs, files in os.walk(root_base, followlinks=True):
            for name in files:
                if not name.endswith(".faiss"):
                    continue
                fp = os.path.join(root, name)
                if _file_ok(fp):
                    out.append(fp)
    return out

def _find_rag_files(*, gold: bool = False) -> Optional[Tuple[str, str]]:
    """Locate FAISS + chunks from pinned Kaggle datasets."""
    if gold:
        pair = _pinned_gold_pair()
        if pair:
            return os.path.abspath(pair[0]), os.path.abspath(pair[1])
        if STRICT_KAGGLE_RAG:
            return None
        pair = _pair_in_dir(KAGGLE_RAG_GOLD)
        if pair:
            return os.path.abspath(pair[0]), os.path.abspath(pair[1])
        return None

    pair = _pinned_primary_pair()
    if pair:
        return os.path.abspath(pair[0]), os.path.abspath(pair[1])
    if STRICT_KAGGLE_RAG:
        return None

    roots: List[str] = []
    for raw in RAG_CANDIDATES:
        if raw and raw not in roots and "gold" not in _norm_path(raw):
            roots.append(raw)
    for extra in (str(_script_dir() / "kaggle_working" / "rag_index"), RAG_WORK_DIR):
        if extra not in roots:
            roots.append(extra)

    for root in roots:
        pair = _pair_in_dir(root)
        if pair:
            return os.path.abspath(pair[0]), os.path.abspath(pair[1])
        if os.path.isdir(root):
            try:
                for name in sorted(os.listdir(root)):
                    sub = os.path.join(root, name)
                    if os.path.isdir(sub) and "gold" not in _norm_path(sub):
                        pair = _pair_in_dir(sub)
                        if pair:
                            return os.path.abspath(pair[0]), os.path.abspath(pair[1])
            except OSError:
                pass

    for ip in _iter_faiss_paths():
        parent = os.path.dirname(ip)
        if _is_gold_rag_path_str(parent):
            continue
        pair = _pair_in_dir(parent)
        if pair:
            return os.path.abspath(pair[0]), os.path.abspath(pair[1])
    return None

def _find_chunks_only() -> Optional[str]:
    """Chunks JSONL without FAISS (build index on the fly)."""
    chunk_names = ("chunks_paper_556.jsonl", "chunks.jsonl")
    for root in list(RAG_CANDIDATES) + [RAG_DOWNLOAD_DIR, str(_script_dir() / "kaggle_working" / "rag_index")]:
        if not root or not os.path.isdir(root):
            continue
        for walk_root, _dirs, files in os.walk(root, followlinks=True):
            if _is_gold_rag_path_str(walk_root):
                continue
            for cn in chunk_names:
                if cn in files:
                    cp = os.path.join(walk_root, cn)
                    if os.path.getsize(cp) > 100:
                        return os.path.abspath(cp)
    return None

def _build_faiss_from_chunks(chunks_path: str, index_path: str) -> bool:
    """Build IndexFlatIP when only chunks.jsonl is available (~556 rows, ~1–2 min on CPU)."""
    import numpy as np

    print(f"  Building FAISS index from {chunks_path} ...")
    rows: List[Dict[str, Any]] = []
    with open(chunks_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    texts = [str(r.get("text", "")).strip() for r in rows]
    if not any(texts):
        return False
    embedder = _load_embedder()
    embs = embedder.encode(texts, batch_size=32, show_progress_bar=False)
    embs = np.asarray(embs, dtype="float32")
    faiss.normalize_L2(embs)
    index = faiss.IndexFlatIP(int(embs.shape[1]))
    index.add(embs)
    os.makedirs(os.path.dirname(index_path) or ".", exist_ok=True)
    faiss.write_index(index, index_path)
    print(f"  Built {index_path} ({index.ntotal} vectors, dim={index.d})")
    return True

def download_rag_dataset() -> Optional[str]:
    """
    Download rag-index when /kaggle/input is empty.
    Tries kagglehub, then ``kaggle datasets download``. Returns folder with index+chunks.
    """
    os.makedirs(RAG_DOWNLOAD_DIR, exist_ok=True)

    # kagglehub (preferred on modern Kaggle)
    try:
        import kagglehub

        for slug in KAGGLE_RAG_DATASET_SLUGS:
            try:
                print(f"  kagglehub: downloading {slug} ...")
                path = kagglehub.dataset_download(slug)
                print(f"  kagglehub: cached at {path}")
                pair = _pair_in_dir(path)
                if pair:
                    return os.path.dirname(pair[0])
                for walk_root, _dirs, _files in os.walk(path, followlinks=True):
                    if _pair_in_dir(walk_root):
                        return walk_root
            except Exception as exc:
                print(f"  kagglehub {slug}: {exc}")
    except ImportError:
        print("  kagglehub not installed (pip install kagglehub)")

    # Kaggle CLI fallback
    import subprocess
    import zipfile

    for slug in KAGGLE_RAG_DATASET_SLUGS:
        slug_dir = os.path.join(RAG_DOWNLOAD_DIR, slug.replace("/", "_"))
        os.makedirs(slug_dir, exist_ok=True)
        try:
            print(f"  kaggle CLI: downloading {slug} ...")
            subprocess.run(
                ["kaggle", "datasets", "download", "-d", slug, "-p", slug_dir, "--unzip", "-q"],
                check=True,
                timeout=900,
            )
            pair = _pair_in_dir(slug_dir)
            if pair:
                return os.path.dirname(pair[0])
            for walk_root, _dirs, _files in os.walk(slug_dir, followlinks=True):
                if _pair_in_dir(walk_root):
                    return walk_root
        except Exception as exc:
            zip_path = os.path.join(slug_dir, "archive.zip")
            if os.path.isfile(zip_path):
                try:
                    with zipfile.ZipFile(zip_path, "r") as zf:
                        zf.extractall(slug_dir)
                    for walk_root, _dirs, _files in os.walk(slug_dir, followlinks=True):
                        if _pair_in_dir(walk_root):
                            return walk_root
                except Exception as zip_exc:
                    print(f"  unzip {slug}: {zip_exc}")
            print(f"  kaggle CLI {slug}: {exc}")

    return None

def _ensure_rag_files(*, gold: bool = False) -> Optional[Tuple[str, str]]:
    """Load RAG from pinned /kaggle/input/datasets/fahim220/* paths."""
    pair = _find_rag_files(gold=gold)
    if pair:
        return pair

    if gold or STRICT_KAGGLE_RAG:
        return None

    kin_empty = os.path.isdir("/kaggle/input") and len(os.listdir("/kaggle/input")) == 0
    if AUTO_DOWNLOAD_RAG and kin_empty:
        print("  /kaggle/input is empty — auto-downloading rag-index (Internet ON) ...")
        downloaded = download_rag_dataset()
        if downloaded and downloaded not in RAG_CANDIDATES:
            RAG_CANDIDATES.insert(1, downloaded)
        pair = _find_rag_files(gold=False)
        if pair:
            return pair

    chunks_path = _find_chunks_only()
    if chunks_path:
        idx_name = "index_paper_556.faiss" if "paper_556" in chunks_path else "index.faiss"
        index_path = os.path.join(RAG_WORK_DIR, idx_name)
        if not _file_ok(index_path):
            if _build_faiss_from_chunks(chunks_path, index_path):
                return index_path, chunks_path
        elif _file_ok(index_path):
            return index_path, chunks_path

    return None

def _diagnose_rag_paths() -> None:
    print(f"  Primary dir: {KAGGLE_RAG_PRIMARY}")
    for label, fp in KAGGLE_RAG_PRIMARY_FILES.items():
        ok = os.path.isfile(fp)
        size = f" ({os.path.getsize(fp) // 1024} KB)" if ok else ""
        print(f"    {label}: {'OK' if ok else 'MISSING'}{size}")
        print(f"      {fp}")
    print(f"  Gold dir: {KAGGLE_RAG_GOLD}")
    for label, fp in KAGGLE_RAG_GOLD_FILES.items():
        ok = os.path.isfile(fp)
        size = f" ({os.path.getsize(fp) // 1024} KB)" if ok else ""
        print(f"    {label}: {'OK' if ok else 'MISSING'}{size}")
        print(f"      {fp}")
    active = _pinned_primary_pair()
    if active:
        print(f"  Active primary pair: {active[0]} + {active[1]}")
    gold = _pinned_gold_pair()
    if gold:
        print(f"  Active gold pair: {gold[0]} + {gold[1]}")

def preflight_rag() -> Optional[Tuple[str, str]]:
    """Print RAG file layout (call from a notebook cell before the benchmark)."""
    print("RAG preflight")
    primary = _ensure_rag_files(gold=False)
    gold = _ensure_rag_files(gold=True)
    if primary:
        ip, cp = primary
        print(f"  PRIMARY index:  {ip}")
        print(f"  PRIMARY chunks: {cp} ({os.path.getsize(cp) // 1024} KB)")
    else:
        print("  PRIMARY: NOT FOUND")
    if gold:
        ip, cp = gold
        print(f"  GOLD index:  {ip}")
        print(f"  GOLD chunks: {cp} ({os.path.getsize(cp) // 1024} KB)")
    else:
        print("  GOLD: not attached (PubMedQA will use primary index)")
    if not primary:
        _diagnose_rag_paths()
    return primary

def _stage_rag_files(index_path: str, chunks_path: str, dest_dir: str = RAG_WORK_DIR) -> Tuple[str, str]:
    """Copy index+chunks to /kaggle/working (reliable FAISS reads)."""
    import shutil

    os.makedirs(dest_dir, exist_ok=True)
    dest_ip = os.path.join(dest_dir, os.path.basename(index_path))
    dest_cp = os.path.join(dest_dir, os.path.basename(chunks_path))
    if not os.path.isfile(dest_ip) or os.path.getsize(dest_ip) != os.path.getsize(index_path):
        shutil.copy2(index_path, dest_ip)
    if not os.path.isfile(dest_cp) or os.path.getsize(dest_cp) != os.path.getsize(chunks_path):
        shutil.copy2(chunks_path, dest_cp)
    print(f"  RAG staged: {dest_ip}")
    return os.path.abspath(dest_ip), os.path.abspath(dest_cp)

def _load_rag_corpus(index_path: str, chunks_path: str) -> Tuple[Any, List[Dict[str, Any]]]:
    index = faiss.read_index(index_path)
    chunks: List[Dict[str, Any]] = []
    with open(chunks_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return index, chunks

def _pin_rag_env(index_path: str, chunks_path: str) -> None:
    os.environ["RAG_INDEX_DIR"] = os.path.dirname(index_path)
    os.environ["RAG_FAISS_INDEX"] = index_path
    os.environ["RAG_CHUNKS_JSONL"] = chunks_path
    os.environ.setdefault("RAG_EMBED_MODEL", RAG_EMBED_MODEL)
    os.environ.setdefault("RAG_EMBED_DEVICE", "cpu")
    os.environ.setdefault("GP_RAG_PAPER_556", "1" if "paper_556" in index_path else "0")

def _reset_rag_state() -> None:
    global _rag_init_done, _rag_index, _rag_chunks, _rag_embedder
    global _rag_index_path, _rag_chunks_path, USE_RAG
    global _rag_gold_index, _rag_gold_chunks, _rag_gold_ready, _rag_gold_datasets
    _rag_init_done = False
    _rag_index = None
    _rag_chunks = []
    _rag_embedder = None
    _rag_index_path = None
    _rag_chunks_path = None
    _rag_gold_index = None
    _rag_gold_chunks = []
    _rag_gold_ready = False
    _rag_gold_datasets = set()
    USE_RAG = True

def _load_embedder():
    """CPU embedder — avoids GPU OOM while the LLM is loaded."""
    try:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(RAG_EMBED_MODEL, device="cpu")
    except Exception as st_exc:
        from transformers import AutoModel, AutoTokenizer
        import torch as _torch

        tok = AutoTokenizer.from_pretrained(RAG_EMBED_MODEL)
        model = AutoModel.from_pretrained(RAG_EMBED_MODEL)
        model.eval()

        class _Wrap:
            def encode(self, text, **_kw):
                with _torch.no_grad():
                    ids = tok(str(text), return_tensors="pt", truncation=True, max_length=512)
                    out = model(**ids).last_hidden_state.mean(dim=1)
                    return out.squeeze(0).numpy()

        print(f"  RAG embedder fallback (transformers): {st_exc}")
        return _Wrap()

def _init_rag() -> bool:
    global _rag_init_done, _rag_index, _rag_chunks, _rag_embedder, USE_RAG
    global _rag_index_path, _rag_chunks_path
    global _rag_gold_index, _rag_gold_chunks, _rag_gold_ready, _rag_gold_datasets

    if _rag_init_done:
        return True

    _diagnose_rag_paths()

    pair = _ensure_rag_files(gold=False)
    if not pair:
        print("RAG primary not found.")
        _diagnose_rag_paths()
        USE_RAG = False
        return False

    src_ip, src_cp = pair
    index_path, chunks_path = _stage_rag_files(src_ip, src_cp, RAG_WORK_DIR)
    _pin_rag_env(index_path, chunks_path)

    try:
        _rag_index, _rag_chunks = _load_rag_corpus(index_path, chunks_path)
        _rag_embedder = _load_embedder()
        _rag_index_path = index_path
        _rag_chunks_path = chunks_path
        print(f"RAG primary ready: {len(_rag_chunks)} chunks, dim={_rag_index.d}")
        print(f"  {index_path}")
        print(f"  {chunks_path}")

        gold_pair = _ensure_rag_files(gold=True)
        if gold_pair:
            g_ip, g_cp = gold_pair
            g_ip, g_cp = _stage_rag_files(g_ip, g_cp, RAG_GOLD_WORK_DIR)
            _rag_gold_index, _rag_gold_chunks = _load_rag_corpus(g_ip, g_cp)
            _rag_gold_ready = True
            _rag_gold_datasets = _detect_gold_datasets(_rag_gold_chunks)
            os.environ["GP_RAG_GOLD_DIR"] = os.path.dirname(g_ip)
            ds_note = ", ".join(sorted(_rag_gold_datasets)) or "unknown"
            print(f"RAG gold ready ({ds_note}): {len(_rag_gold_chunks)} chunks, dim={_rag_gold_index.d}")
            print(f"  {g_ip}")
            print(f"  {g_cp}")
        else:
            print("RAG gold not found — PubMedQA uses primary index")

        _rag_init_done = True
        return True
    except Exception as exc:
        print(f"RAG initialization failed: {exc}")
        import traceback

        traceback.print_exc()
        USE_RAG = False
        return False

def _search_rag(
    query: str,
    index,
    chunks: List[Dict[str, Any]],
    top_k: int = 3,
    *,
    source_prefix: Optional[str] = None,
) -> Optional[str]:
    if index is None or _rag_embedder is None or not chunks:
        return None
    search_k = min(len(chunks), max(top_k * 12, top_k) if source_prefix else top_k)
    emb = _rag_embedder.encode(query)
    if hasattr(emb, "astype"):
        emb = emb.astype("float32")
    else:
        import numpy as np

        emb = np.asarray(emb, dtype="float32")
    _D, idxs = index.search(emb.reshape(1, -1), k=search_k)
    parts: List[str] = []
    for rank, idx in enumerate(idxs[0], start=1):
        if idx < 0 or idx >= len(chunks):
            continue
        chunk = chunks[int(idx)]
        if source_prefix:
            src = str(chunk.get("source", ""))
            if not src.startswith(source_prefix):
                continue
        parts.append(
            f"[{rank}] {chunk.get('title', 'Untitled')}\n"
            f"Source: {chunk.get('source', 'Unknown')}\n"
            f"{chunk.get('text', '')}"
        )
        if len(parts) >= top_k:
            break
    return "\n\n".join(parts) if parts else None


def get_rag_context(query: str, dataset_name: str = "") -> Optional[str]:
    if not USE_RAG or not _rag_init_done:
        return None
    prefix = _gold_source_prefix(dataset_name)
    if _rag_gold_ready and _rag_gold_index is not None and prefix:
        if dataset_name in _rag_gold_datasets:
            ctx = _search_rag(
                query, _rag_gold_index, _rag_gold_chunks, source_prefix=prefix
            )
            if ctx:
                return ctx
    try:
        return _search_rag(query, _rag_index, _rag_chunks)
    except Exception as exc:
        print(f"RAG retrieval failed: {exc}")
        return None


# ──────────────────────────────────────────────────────────────
# RETRIEVAL METRICS (Recall@K, MRR) — no LLM required
# ──────────────────────────────────────────────────────────────
def _doc_matches_relevant(doc_id: str, relevant_id: str) -> bool:
    doc_id = str(doc_id or "")
    relevant_id = str(relevant_id or "")
    if not doc_id or not relevant_id:
        return False
    if doc_id == relevant_id:
        return True
    return doc_id.startswith(relevant_id + "_")


def _relevant_hit_in_list(ranked: List[str], relevant_ids: Set[str]) -> bool:
    for doc in ranked:
        for r in relevant_ids:
            if _doc_matches_relevant(str(doc), r):
                return True
    return False


def _recall_at_k(ranked: List[str], relevant_ids: Set[str], k: int) -> float:
    if not relevant_ids:
        return float("nan")
    k = max(1, int(k))
    top = [str(x) for x in ranked[:k] if str(x)]
    found = sum(1 for gold in relevant_ids if _relevant_hit_in_list(top, {gold}))
    return float(found) / float(len(relevant_ids))


def _mrr(ranked: List[str], relevant_ids: Set[str]) -> float:
    if not relevant_ids:
        return float("nan")
    for rank, doc_id in enumerate(ranked, start=1):
        for gold in relevant_ids:
            if _doc_matches_relevant(str(doc_id), gold):
                return 1.0 / float(rank)
    return 0.0


def _compute_retrieval_metrics(
    ranked: List[str],
    relevant_ids: Set[str],
    ks: Tuple[int, ...] = RETRIEVAL_KS,
) -> Dict[str, float]:
    out: Dict[str, float] = {"mrr": _mrr(ranked, relevant_ids)}
    for k in ks:
        out[f"recall_at_{k}"] = _recall_at_k(ranked, relevant_ids, k)
    return out


def _rag_relevant_source_ids(item: Dict[str, Any], dataset_name: str) -> Set[str]:
    """Gold chunk ids for Recall@K / MRR (prefix match allows _long / _0 suffixes)."""
    qid = str(item.get("id") or item.get("pubid") or "").strip()
    if not qid:
        return set()
    if dataset_name == "pubmedqa":
        return {f"pubmedqa_{qid}", f"pubmedqa_{qid}_long"}
    if dataset_name == "medqa":
        return {f"medqa_{qid}", f"medqa_{qid}_long"}
    if dataset_name == "mmlu_med":
        return {f"mmlu_med_{qid}", f"mmlu_med_{qid}_long"}
    return set()


def _search_rag_ranked(
    query: str,
    index,
    chunks: List[Dict[str, Any]],
    top_k: int = RETRIEVAL_TOP_K,
    *,
    source_prefix: Optional[str] = None,
) -> List[str]:
    """Return ranked source ids (for Recall@K / MRR)."""
    if index is None or _rag_embedder is None or not chunks:
        return []
    search_k = min(len(chunks), max(top_k * 12, top_k) if source_prefix else top_k)
    emb = _rag_embedder.encode(query)
    if hasattr(emb, "astype"):
        emb = emb.astype("float32")
    else:
        import numpy as np

        emb = np.asarray(emb, dtype="float32")
    _D, idxs = index.search(emb.reshape(1, -1), k=search_k)
    ranked: List[str] = []
    for idx in idxs[0]:
        if idx < 0 or idx >= len(chunks):
            continue
        chunk = chunks[int(idx)]
        src = str(chunk.get("source") or "").strip()
        if not src:
            continue
        if source_prefix and not src.startswith(source_prefix):
            continue
        ranked.append(src)
        if len(ranked) >= top_k:
            break
    return ranked


def get_ranked_sources(query: str, dataset_name: str = "") -> Tuple[List[str], str]:
    """
    Ranked source ids + which index was used.
    Prefers gold index with dataset prefix when available.
    """
    if not USE_RAG or not _rag_init_done:
        return [], "none"
    prefix = _gold_source_prefix(dataset_name)
    if _rag_gold_ready and _rag_gold_index is not None and prefix:
        if dataset_name in _rag_gold_datasets or dataset_name == "pubmedqa":
            ranked = _search_rag_ranked(
                query,
                _rag_gold_index,
                _rag_gold_chunks,
                top_k=RETRIEVAL_TOP_K,
                source_prefix=prefix,
            )
            if ranked:
                return ranked, "gold"
            # Gold index present but prefix filter empty — try gold without filter
            ranked = _search_rag_ranked(
                query, _rag_gold_index, _rag_gold_chunks, top_k=RETRIEVAL_TOP_K
            )
            if ranked:
                return ranked, "gold_unfiltered"
    try:
        ranked = _search_rag_ranked(query, _rag_index, _rag_chunks, top_k=RETRIEVAL_TOP_K)
        return ranked, "primary"
    except Exception as exc:
        print(f"RAG ranked retrieval failed: {exc}")
        return [], "error"


def run_retrieval_metrics_test() -> Optional[Dict[str, Any]]:
    """
    Retrieval-only eval: Recall@K + MRR (no LLM generation).
    Meaningful for PubMedQA against gold ``pubmedqa_*`` chunks.
    MedQA/MMLU are evaluable only if gold index has ``medqa_*`` / ``mmlu_med_*`` sources.
    """
    print(f"\n{'=' * 80}")
    print("RETRIEVAL METRICS ONLY (Recall@K + MRR) — no LLM")
    print(f"{'=' * 80}")
    caps = ", ".join(f"{k}={v}" for k, v in DATASET_MAX_ITEMS.items())
    print(f"Plan: {caps} | ks={list(RETRIEVAL_KS)} | top_k={RETRIEVAL_TOP_K}")

    _reset_rag_state()
    rag_ok = _init_rag()
    if not rag_ok:
        print("Aborting: RAG index required for retrieval metrics.")
        return None

    print(f"Gold datasets detected: {sorted(_rag_gold_datasets) or '(none)'}")
    results: Dict[str, Any] = {
        "mode": "retrieval_only",
        "ks": list(RETRIEVAL_KS),
        "top_k": RETRIEVAL_TOP_K,
        "datasets": {},
    }
    all_rows: List[Dict[str, Any]] = []

    for dataset_name in ["medqa", "pubmedqa", "mmlu_med"]:
        print(f"\nRetrieving: {dataset_name.upper()}")
        max_items = DATASET_MAX_ITEMS.get(dataset_name, 34)
        if max_items <= 0:
            print(f"   Skipped (max_items={max_items})")
            continue
        items, _labels = load_dataset_items(dataset_name, max_items)
        if not items:
            print("   No items, skipping")
            continue

        per_query: List[Dict[str, float]] = []
        n_eval = 0
        n_skip = 0
        index_used_counts: Dict[str, int] = {}

        for i, item in enumerate(items, start=1):
            rel = _rag_relevant_source_ids(item, dataset_name)
            if not rel:
                n_skip += 1
                continue
            ranked, index_used = get_ranked_sources(item["question"], dataset_name)
            index_used_counts[index_used] = index_used_counts.get(index_used, 0) + 1
            metrics = _compute_retrieval_metrics(ranked, rel, ks=RETRIEVAL_KS)
            # Not evaluable if gold sources cannot exist in the active index
            gold_in_index = False
            if index_used.startswith("gold"):
                gold_in_index = True
            elif dataset_name == "pubmedqa" and "pubmedqa" in _rag_gold_datasets:
                gold_in_index = True
            elif dataset_name in _rag_gold_datasets:
                gold_in_index = True

            row = {
                "benchmark": dataset_name,
                "question_id": str(item.get("id") or item.get("pubid") or i),
                "question": item.get("question", ""),
                "relevant_sources": sorted(rel),
                "ranked_sources": ranked,
                "index_used": index_used,
                "retrieval_evaluable": bool(rel) and (gold_in_index or any(
                    any(s.startswith(p) for p in ("pubmedqa_", "medqa_", "mmlu_med_"))
                    for s in ranked
                )),
                **metrics,
            }
            all_rows.append(row)
            if row["retrieval_evaluable"]:
                per_query.append(metrics)
                n_eval += 1
            else:
                n_skip += 1

            if i == 1 or i % 25 == 0 or i == len(items):
                print(f"      Processed {i}/{len(items)} | evaluable={n_eval}")

        summary: Dict[str, Any] = {
            "n_items": len(items),
            "n_evaluable": n_eval,
            "n_skipped_or_na": n_skip,
            "index_used_counts": index_used_counts,
        }
        if per_query:
            for k in RETRIEVAL_KS:
                key = f"recall_at_{k}"
                vals = [float(r[key]) for r in per_query if r.get(key) == r.get(key)]
                summary[f"{key}_mean"] = round(sum(vals) / len(vals), 4) if vals else None
            mrr_vals = [float(r["mrr"]) for r in per_query if r.get("mrr") == r.get("mrr")]
            summary["mrr_mean"] = round(sum(mrr_vals) / len(mrr_vals), 4) if mrr_vals else None
        else:
            summary["note"] = (
                "No evaluable queries — gold index lacks matching source prefixes "
                f"for {dataset_name} (need pubmedqa_* / medqa_* / mmlu_med_*)."
            )
        results["datasets"][dataset_name] = summary
        print(f"   {dataset_name}: evaluable={n_eval}/{len(items)}")
        if summary.get("mrr_mean") is not None:
            parts = [f"MRR={summary['mrr_mean']:.4f}"]
            for k in RETRIEVAL_KS:
                v = summary.get(f"recall_at_{k}_mean")
                if v is not None:
                    parts.append(f"R@{k}={v:.4f}")
            print("   " + " | ".join(parts))
        elif summary.get("note"):
            print(f"   {summary['note']}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_json = os.path.join(OUTPUT_DIR, "retrieval_metrics.json")
    out_csv = os.path.join(OUTPUT_DIR, "retrieval_metrics_rows.csv")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"summary": results, "rows": all_rows}, f, indent=2, ensure_ascii=False)
    import csv

    fields = [
        "benchmark",
        "question_id",
        "index_used",
        "retrieval_evaluable",
        "mrr",
        *[f"recall_at_{k}" for k in RETRIEVAL_KS],
        "relevant_sources",
        "ranked_sources",
        "question",
    ]
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for row in all_rows:
            out = dict(row)
            out["relevant_sources"] = "|".join(row.get("relevant_sources") or [])
            out["ranked_sources"] = "|".join(row.get("ranked_sources") or [])
            w.writerow(out)

    print(f"\n{'=' * 80}")
    print("RETRIEVAL SUMMARY")
    print(f"{'=' * 80}")
    print(f"Saved: {out_json}")
    print(f"Saved: {out_csv}")
    for ds, summary in results["datasets"].items():
        if summary.get("mrr_mean") is None:
            print(f"  {ds}: N/A (evaluable={summary.get('n_evaluable', 0)})")
            continue
        parts = [f"MRR={summary['mrr_mean']:.4f}"]
        for k in RETRIEVAL_KS:
            v = summary.get(f"recall_at_{k}_mean")
            if v is not None:
                parts.append(f"R@{k}={v:.4f}")
        print(f"  {ds}: n={summary['n_evaluable']} | " + " | ".join(parts))
    return results


# ──────────────────────────────────────────────────────────────
# DATASETS
# ──────────────────────────────────────────────────────────────
def _flatten_pubmed_context(raw: str) -> str:
    raw = (raw or "").strip()
    if not raw:
        return ""
    if raw.startswith("{") and "contexts" in raw:
        try:
            import ast

            obj = ast.literal_eval(raw)
            ctxs = obj.get("contexts") if isinstance(obj, dict) else None
            if isinstance(ctxs, list) and ctxs:
                return "\n\n".join(str(c).strip() for c in ctxs if c)
        except (SyntaxError, ValueError, TypeError):
            pass
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                ctxs = obj.get("contexts")
                if isinstance(ctxs, list):
                    return "\n\n".join(str(c).strip() for c in ctxs if c)
                return "\n".join(str(v) for v in obj.values() if v)
        except json.JSONDecodeError:
            pass
    return raw

def _normalize_pubmed_label(text: str) -> str:
    t = (text or "").lower().strip()
    if t in {"yes", "no", "maybe"}:
        return t
    m = re.match(r"^(yes|no|maybe)\b", t)
    if m:
        return m.group(1)
    if "yes" in t and "no" not in t:
        return "yes"
    if "no" in t and "yes" not in t:
        return "no"
    return "maybe"

def _rows_to_items_labels(rows: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[str]]:
    items: List[Dict[str, Any]] = []
    labels: List[str] = []
    for row in rows:
        q = str(row.get("question") or "").strip()
        choices = row.get("choices") or []
        if isinstance(choices, str):
            try:
                choices = json.loads(choices)
            except json.JSONDecodeError:
                choices = [choices]
        ctx = str(row.get("context") or row.get("context_raw_stored") or "")
        ans = str(row.get("answer") or row.get("label") or "").strip()
        if not q:
            continue
        if choices:
            labels.append(ans.upper()[:1] if len(ans) == 1 else ans)
        else:
            labels.append(_normalize_pubmed_label(ans))
        items.append(
            {
                "id": str(row.get("id") or row.get("pubid") or row.get("question_id") or ""),
                "question": q,
                "choices": list(choices),
                "context": ctx,
            }
        )
    return items, labels

def _find_benchmark_jsonl(dataset_name: str) -> Optional[str]:
    """JSONL under cache dir or /kaggle/input (optional uploaded benchmark dataset)."""
    names = _DATASET_JSONL_NAMES.get(dataset_name, ())
    roots = [DATASET_CACHE_DIR, "/kaggle/input", "/kaggle/working"]
    for root in roots:
        if not os.path.isdir(root):
            continue
        for name in names:
            direct = os.path.join(root, name)
            if os.path.isfile(direct):
                return os.path.abspath(direct)
        for walk_root, _dirs, files in os.walk(root, followlinks=True):
            for name in names:
                if name in files:
                    return os.path.abspath(os.path.join(walk_root, name))
    return None

def _load_jsonl_rows(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def _cache_dataset_jsonl(dataset_name: str, rows: List[Dict[str, Any]]) -> str:
    os.makedirs(DATASET_CACHE_DIR, exist_ok=True)
    out = os.path.join(DATASET_CACHE_DIR, f"{dataset_name}.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out

def _try_load_via_eval_benchmarks(dataset_name: str, max_items: int) -> Optional[Tuple[List[Dict[str, Any]], List[str]]]:
    """Use repo eval_benchmarks._load_items when Green-AI is cloned on Kaggle."""
    bench = _script_dir()
    if not (bench / "eval_benchmarks.py").is_file():
        return None
    import sys

    if str(bench) not in sys.path:
        sys.path.insert(0, str(bench))
    try:
        from eval_benchmarks import _load_items

        rows = _load_items(dataset_name, "", max_items, SUBSET_SEED)
        if not rows:
            return None
        _cache_dataset_jsonl(dataset_name, rows)
        return _rows_to_items_labels(rows)
    except Exception as exc:
        print(f"   eval_benchmarks loader failed ({dataset_name}): {exc}")
        return None

def _load_medqa_hf(max_items: int) -> List[Dict[str, Any]]:
    ds = load_dataset("nnilayy/medqa-usmle", split="validation")
    rows: List[Dict[str, Any]] = []
    for row in ds:
        if len(rows) >= max_items:
            break
        q = " ".join(p for p in (row.get("sent1", ""), row.get("sent2", "")) if p).strip()
        choices = [str(row.get(f"ending{i}", "") or "") for i in range(4)]
        if not q or not all(c.strip() for c in choices):
            continue
        rows.append(
            {
                "id": str(row.get("id", len(rows))),
                "question": q,
                "choices": choices,
                "answer": chr(ord("A") + int(row.get("label", 0))),
            }
        )
    return rows

def _load_pubmedqa_hf(max_items: int) -> List[Dict[str, Any]]:
    """
    Load PubMedQA questions up to max_items.

    - Retrieval-only / large n: use full pqa_labeled (1000), then fill from pqa_artificial.
    - Small LLM pilots: keep seeded holdout of pqa_labeled (default 20%).
    """
    use_holdout = (
        not RUN_RETRIEVAL_ONLY
        and max_items < 1000
        and os.environ.get("PUBMEDQA_USE_HOLDOUT", "1").strip().lower()
        not in ("0", "false", "no")
    )

    def _rows_from_split(config: str, limit: int) -> List[Dict[str, Any]]:
        ds = load_dataset("pubmed_qa", config, split="train")
        out: List[Dict[str, Any]] = []
        for row in ds:
            if len(out) >= limit:
                break
            q = str(row.get("question") or "").strip()
            ctx = _flatten_pubmed_context(str(row.get("context") or ""))
            dec = _normalize_pubmed_label(str(row.get("final_decision") or row.get("long_answer") or ""))
            if not q or not dec:
                continue
            pid = str(row.get("pubid", row.get("id", ""))).strip()
            out.append(
                {
                    "id": pid,
                    "question": q,
                    "context": ctx,
                    "answer": dec,
                    "choices": [],
                    "source_tag": config,
                }
            )
        return out

    if use_holdout:
        ds = load_dataset("pubmed_qa", "pqa_labeled", split="train")
        all_rows: List[Dict[str, Any]] = []
        for row in ds:
            q = str(row.get("question") or "").strip()
            ctx = _flatten_pubmed_context(str(row.get("context") or ""))
            dec = _normalize_pubmed_label(str(row.get("final_decision") or row.get("long_answer") or ""))
            if not q or not dec:
                continue
            pid = str(row.get("pubid", row.get("id", "")))
            all_rows.append(
                {
                    "id": pid,
                    "question": q,
                    "context": ctx,
                    "answer": dec,
                    "choices": [],
                    "source_tag": "pqa_labeled",
                }
            )
        by_id = {r["id"]: r for r in all_rows if r.get("id")}
        ids = sorted(by_id.keys())
        rng = random.Random(PUBMEDQA_HOLDOUT_SEED)
        order = list(ids)
        rng.shuffle(order)
        n_hold = max(1, int(round(len(order) * PUBMEDQA_HOLDOUT_FRAC)))
        eval_ids = order[:n_hold]
        rows = [by_id[i] for i in eval_ids]
        print(
            f"   PubMedQA holdout: {len(rows)} eval / {len(all_rows)} total "
            f"(seed={PUBMEDQA_HOLDOUT_SEED}, frac={PUBMEDQA_HOLDOUT_FRAC})"
        )
        return rows[:max_items]

    # Large-n / retrieval path: all labeled, then artificial to reach max_items.
    rows = _rows_from_split("pqa_labeled", max_items)
    print(f"   PubMedQA pqa_labeled: {len(rows)}", flush=True)
    if len(rows) < max_items:
        need = max_items - len(rows)
        print(f"   Filling +{need} from pqa_artificial...", flush=True)
        extra = _rows_from_split("pqa_artificial", need)
        # Avoid id collisions with labeled
        seen = {r["id"] for r in rows if r.get("id")}
        for r in extra:
            if r.get("id") and r["id"] in seen:
                continue
            rows.append(r)
            if r.get("id"):
                seen.add(r["id"])
            if len(rows) >= max_items:
                break
        print(f"   PubMedQA total loaded: {len(rows)} (target={max_items})", flush=True)
    return rows[:max_items]

def _load_mmlu_med_hf(max_items: int) -> List[Dict[str, Any]]:
    split = MMLU_MED_SPLIT if MMLU_MED_SPLIT in ("dev", "validation", "test", "train") else "test"
    rows: List[Dict[str, Any]] = []
    for subj in _MMLU_SUBJECTS:
        if len(rows) >= max_items:
            break
        ds = load_dataset("cais/mmlu", subj, split=split)
        for i, row in enumerate(ds):
            if len(rows) >= max_items:
                break
            q = str(row.get("question") or "").strip()
            choices = [str(c) for c in row.get("choices", [])]
            ans = row.get("answer", 0)
            if isinstance(ans, str):
                label = ans.strip().upper()[:1]
            else:
                label = chr(ord("A") + int(ans))
            if not q or len(choices) < 2:
                continue
            rows.append(
                {
                    "id": f"{subj}_{i}",
                    "subject": subj,
                    "question": q,
                    "choices": choices,
                    "answer": label,
                }
            )
    print(f"   MMLU-Med split={split!r} -> {len(rows)} items")
    return rows

def preflight_datasets() -> Dict[str, int]:
    """Verify benchmark datasets load (call before run_model_test)."""
    print("Dataset preflight (Internet required for first HF download)")
    counts: Dict[str, int] = {}
    for name, cap in DATASET_MAX_ITEMS.items():
        jsonl = _find_benchmark_jsonl(name)
        if jsonl:
            n = len(_load_jsonl_rows(jsonl))
            print(f"  {name}: JSONL {jsonl} ({n} rows)")
            counts[name] = min(n, cap)
            continue
        try:
            probe = 5
            if name == "medqa":
                n = len(_load_medqa_hf(probe))
            elif name == "pubmedqa":
                n = len(_load_pubmedqa_hf(probe))
            else:
                n = len(_load_mmlu_med_hf(probe))
            print(f"  {name}: HuggingFace OK (probe {n} rows, cap={cap})")
            counts[name] = cap
        except Exception as exc:
            print(f"  {name}: FAILED — {exc}")
            counts[name] = 0
    return counts

def preflight_all() -> None:
    """Check RAG index + benchmark datasets."""
    print("=" * 60)
    print("PREFLIGHT")
    print("=" * 60)
    print("\n--- RAG ---")
    preflight_rag()
    print("\n--- Benchmark datasets ---")
    preflight_datasets()
    print("=" * 60)

def load_dataset_items(dataset_name: str, max_items: int) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Load eval items: cached JSONL -> eval_benchmarks -> HuggingFace -> cache."""
    # 1) Optional JSONL on Kaggle input or prior cache
    jsonl = _find_benchmark_jsonl(dataset_name)
    if jsonl:
        rows = _load_jsonl_rows(jsonl)[:max_items]
        print(f"   Loaded {len(rows)} from JSONL: {jsonl}")
        return _rows_to_items_labels(rows)

    # 2) Repo harness (matches paper eval splits)
    via_repo = _try_load_via_eval_benchmarks(dataset_name, max_items)
    if via_repo:
        items, labels = via_repo
        print(f"   Loaded {len(items)} via eval_benchmarks.py")
        return items[:max_items], labels[:max_items]

    # 3) HuggingFace + cache for offline re-runs
    if dataset_name == "medqa":
        rows = _load_medqa_hf(max_items)
    elif dataset_name == "pubmedqa":
        rows = _load_pubmedqa_hf(max_items)
    elif dataset_name == "mmlu_med":
        rows = _load_mmlu_med_hf(max_items)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    if rows:
        cached = _cache_dataset_jsonl(dataset_name, rows)
        print(f"   Cached -> {cached}")

    items, labels = _rows_to_items_labels(rows)
    if items:
        print(f"   Sample keys for {dataset_name}: {list(items[0].keys())}")
    print(f"   Loaded {len(items)} valid items from {dataset_name}")
    return items, labels

# ──────────────────────────────────────────────────────────────
# PROMPTS
# ──────────────────────────────────────────────────────────────
def _build_mcq_prompt(question: str, choices: List[str], context: str = "", use_rag: bool = False) -> str:
    options = "\n".join(f"{chr(ord('A') + i)}. {c}" for i, c in enumerate(choices))
    if use_rag and context and len(context.strip()) > 50:
        return (
            "Use the following medical reference to help answer the question.\n\n"
            f"Reference:\n{context.strip()}\n\n"
            f"Question: {question}\n\n"
            f"Options:\n{options}\n\n"
            f"{_MCQ_TAIL}"
        )
    return f"Question: {question}\n\nOptions:\n{options}\n\n{_MCQ_TAIL}"

def _build_pubmedqa_prompt(question: str, context: str, rag_context: str = "") -> str:
    suffix = (
        "Answer with exactly one word: yes, no, or maybe. "
        "If the abstract clearly contradicts the question, answer: no. "
        "If the evidence is insufficient or mixed, answer: maybe. "
        "Do not explain.\n\nFinal answer (yes, no, or maybe):"
    )
    if context.strip():
        base = (
            "Read the biomedical abstract below, then answer the question.\n\n"
            f"Abstract:\n{context.strip()}\n\n"
            f"Question: {question}\n\n"
            f"{suffix}"
        )
    else:
        base = f"{question}\n\n{suffix}"
    if rag_context and len(rag_context.strip()) > 50:
        return (
            "Additional retrieved references (use if relevant to the abstract):\n"
            f"{rag_context.strip()}\n\n"
            f"{base}"
        )
    return base

def build_prompt(item: Dict[str, Any], dataset_name: str, *, use_rag: bool, rag_context: Optional[str]) -> str:
    if dataset_name in {"medqa", "mmlu_med"}:
        return _build_mcq_prompt(
            item["question"],
            item["choices"],
            context=rag_context or "",
            use_rag=use_rag,
        )
    return _build_pubmedqa_prompt(item["question"], item.get("context", ""), rag_context or "")

# ──────────────────────────────────────────────────────────────
# GENERATION
# ──────────────────────────────────────────────────────────────
def _patch_generation_config(model) -> None:
    """Phi-3 ships max_length=131072; patch so only max_new_tokens is needed (no TF5 spam)."""
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is None:
        return
    try:
        gen_cfg.max_length = MAX_SEQ_LEN
        gen_cfg.do_sample = False
        gen_cfg.temperature = None
        gen_cfg.top_p = None
        gen_cfg.top_k = None
    except Exception:
        pass

def _is_gemma_family(name: str) -> bool:
    low = (name or "").lower()
    return "gemma" in low or "medgemma" in low


def _tokenizer_model_name(tokenizer) -> str:
    return str(getattr(tokenizer, "name_or_path", "") or MODEL_ID).lower()


def _text_tokenizer(tokenizer):
    """MedGemma/Gemma3 return a ProcessorMixin; MCQ is text-only — use inner tokenizer."""
    inner = getattr(tokenizer, "tokenizer", None)
    if inner is not None and callable(getattr(inner, "encode", None)):
        return inner
    return tokenizer


def _uses_gemma_processor(tokenizer) -> bool:
    """Gemma3/MedGemma must tokenize via the processor — inner tokenizer IDs crash CUDA."""
    if getattr(tokenizer, "tokenizer", None) is None:
        return False
    name = _tokenizer_model_name(tokenizer.tokenizer) or _tokenizer_model_name(tokenizer)
    return _is_gemma_family(name)


def _chat_messages(user_content: str, *, multimodal_processor: bool) -> List[Dict[str, Any]]:
    """MedGemma/Gemma3 processors require content=[{type,text}, ...], not a plain string."""
    if multimodal_processor:
        return [{"role": "user", "content": [{"type": "text", "text": user_content}]}]
    return [{"role": "user", "content": user_content}]


def _format_for_model(tokenizer, user_content: str) -> str:
    """
    Format a single-turn user message using the model's chat template when available.
    Explicitly handles Gemma / MedGemma, then falls back to generic chat or raw text.
    """
    messages = [{"role": "user", "content": user_content}]
    enc_tok = _text_tokenizer(tokenizer)
    name = _tokenizer_model_name(enc_tok) or _tokenizer_model_name(tokenizer)
    tmpl = getattr(enc_tok, "chat_template", None) or getattr(tokenizer, "chat_template", None)

    if tmpl and _is_gemma_family(name):
        tpl_kw: Dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        try:
            return enc_tok.apply_chat_template(messages, enable_thinking=False, **tpl_kw)
        except TypeError:
            return enc_tok.apply_chat_template(messages, **tpl_kw)

    if tmpl:
        return enc_tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    return user_content


def _prepare_generation_inputs(
    tokenizer, prompt: str
) -> Tuple[Dict[str, Any], int, Any]:
    """
    Build model inputs. Gemma3/MedGemma processors must tokenize themselves
    (inner tokenizer IDs → cudaErrorIllegalAddress on generate).
    """
    dev_tok = tokenizer
    if _uses_gemma_processor(tokenizer):
        messages = _chat_messages(prompt, multimodal_processor=True)
        tpl_kw: Dict[str, Any] = {
            "tokenize": True,
            "return_dict": True,
            "return_tensors": "pt",
            "add_generation_prompt": True,
        }
        try:
            batch = tokenizer.apply_chat_template(messages, enable_thinking=False, **tpl_kw)
        except TypeError:
            batch = tokenizer.apply_chat_template(messages, **tpl_kw)
        inputs = dict(batch) if not isinstance(batch, dict) else batch
        input_len = int(inputs["input_ids"].shape[-1])
        return inputs, input_len, dev_tok

    enc_tok = _text_tokenizer(tokenizer)
    formatted = _format_for_model(tokenizer, prompt)
    batch = enc_tok(
        formatted,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_SEQ_LEN,
    )
    inputs = dict(batch)
    input_len = int(inputs["input_ids"].shape[-1])
    return inputs, input_len, enc_tok


def generate_answer(model, tokenizer, prompt: str, max_new_tokens: int) -> Tuple[str, float]:
    inputs, input_len, decode_tok = _prepare_generation_inputs(tokenizer, prompt)
    dev = getattr(model, "device", None) or next(model.parameters()).device
    inputs = {k: v.to(dev) if torch.is_tensor(v) else v for k, v in inputs.items()}
    enc_tok = _text_tokenizer(tokenizer)
    pad_id = getattr(enc_tok, "pad_token_id", None) or getattr(enc_tok, "eos_token_id", None)

    start = time.perf_counter()
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
            use_cache=True,
        )
    latency = time.perf_counter() - start
    new_tokens = outputs[0][input_len:]
    if hasattr(decode_tok, "decode"):
        text = decode_tok.decode(new_tokens, skip_special_tokens=True).strip()
    else:
        text = enc_tok.decode(new_tokens, skip_special_tokens=True).strip()
    return text, latency

# ──────────────────────────────────────────────────────────────
# METRICS
# ──────────────────────────────────────────────────────────────
def calculate_accuracy(predictions: List[str], gold_labels: List[str]) -> float:
    correct = 0
    for pred, gold in zip(predictions, gold_labels):
        gold_u = gold.upper()
        match = re.search(r"\b([ABCD])\b", pred.upper())
        if match:
            if match.group(1) == gold_u:
                correct += 1
            continue
        pred_l = pred.lower()
        if "yes" in pred_l and "no" not in pred_l:
            pred_norm = "yes"
        elif "no" in pred_l and "yes" not in pred_l:
            pred_norm = "no"
        else:
            pred_norm = "maybe"
        if pred_norm == gold.lower():
            correct += 1
    return correct / len(predictions) if predictions else 0.0


def _parse_prediction(pred: str, dataset_name: str) -> str:
    if dataset_name in {"medqa", "mmlu_med"}:
        m = re.search(r"\b([ABCD])\b", (pred or "").upper())
        return m.group(1) if m else ""
    pred_l = (pred or "").lower()
    if "yes" in pred_l and "no" not in pred_l:
        return "yes"
    if "no" in pred_l and "yes" not in pred_l:
        return "no"
    return "maybe"


def _is_correct(pred: str, gold: str, dataset_name: str) -> bool:
    parsed = _parse_prediction(pred, dataset_name)
    if not parsed:
        return False
    return parsed.upper() == str(gold).upper() if dataset_name != "pubmedqa" else parsed == str(gold).lower()


def _faithfulness_answer_text(item: Dict[str, Any], pred_text: str, parsed: str, dataset_name: str) -> str:
    if dataset_name in {"medqa", "mmlu_med"} and parsed:
        choices = item.get("choices") or []
        idx = ord(parsed) - ord("A")
        opt = choices[idx] if 0 <= idx < len(choices) else ""
        if opt:
            return f"Selected MCQ option: {parsed}. Option text: {opt}"
        return f"Selected MCQ option: {parsed}."
    return (pred_text or "").strip()


def _faithfulness_context(
    item: Dict[str, Any],
    dataset_name: str,
    *,
    use_rag: bool,
    rag_context: Optional[str],
) -> str:
    if use_rag and rag_context and len(rag_context.strip()) > 50:
        return rag_context.strip()[:FAITHFULNESS_MAX_CTX_CHARS]
    # NoRAG grounding: PubMedQA abstract; MCQ uses question+options as weak grounding
    if dataset_name == "pubmedqa":
        ctx = str(item.get("context") or "").strip()
        return ctx[:FAITHFULNESS_MAX_CTX_CHARS] if ctx else ""
    choices = item.get("choices") or []
    opts = "\n".join(f"{chr(ord('A') + i)}. {c}" for i, c in enumerate(choices))
    return f"Question: {item.get('question', '')}\n\nOptions:\n{opts}"[:FAITHFULNESS_MAX_CTX_CHARS]


_FAITH_JUDGE_SYSTEM = (
    "You are a strict medical NLP evaluator. Judge whether the ANSWER is faithful to CONTEXT.\n"
    "Score FAITHFULNESS from 0 to 100 (integer): how much of the ANSWER is supported by CONTEXT.\n"
    "Reply with JSON only: {\"faithfulness\": <int>, \"note\": \"<short reason>\"}"
)


def _build_faithfulness_judge_prompt(question: str, context: str, answer: str) -> str:
    return (
        f"{_FAITH_JUDGE_SYSTEM}\n\n"
        f"QUESTION:\n{question}\n\n"
        f"CONTEXT (only source of truth):\n{context}\n\n"
        f"ANSWER to score:\n{answer}\n\n"
        "JSON:"
    )


def _parse_faithfulness_score(text: str) -> Tuple[float, str]:
    raw = (text or "").strip()
    m = re.search(r"\{[^{}]*\}", raw, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            score = float(obj.get("faithfulness", obj.get("score", float("nan"))))
            note = str(obj.get("note") or obj.get("reason") or "").strip()
            if score == score:
                return max(0.0, min(100.0, score)), note
        except (json.JSONDecodeError, TypeError, ValueError):
            pass
    m2 = re.search(r"\b(\d{1,3})\b", raw)
    if m2:
        return max(0.0, min(100.0, float(m2.group(1)))), raw[:200]
    return float("nan"), raw[:200]


def score_faithfulness_rows(
    model,
    tokenizer,
    rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Score faithfulness with the loaded model as local judge (same GPU session)."""
    scored: List[Dict[str, Any]] = []
    by_key: Dict[str, List[float]] = {}
    for i, row in enumerate(rows, start=1):
        if FAITHFULNESS_RAG_ONLY and not row.get("rag_flag"):
            continue
        ctx = str(row.get("retrieved_context") or "").strip()
        ans = str(row.get("faithfulness_answer") or row.get("prediction_text") or "").strip()
        q = str(row.get("question") or "").strip()
        if not ctx or not ans:
            continue
        prompt = _build_faithfulness_judge_prompt(q, ctx, ans)
        try:
            out, _lat = generate_answer(model, tokenizer, prompt, FAITHFULNESS_MAX_NEW_TOKENS)
            score, note = _parse_faithfulness_score(out)
        except Exception as exc:
            score, note = float("nan"), f"error: {exc}"
            out = ""
        rec = {
            **{k: row.get(k) for k in (
                "model_name", "benchmark", "config", "question_id", "question",
                "parsed_prediction", "gold_label", "rag_flag", "correct",
            )},
            "faithfulness": None if score != score else round(score, 2),
            "hallucination_rate": None if score != score else round(100.0 - score, 2),
            "note": note,
            "judge_raw": (out or "")[:500],
        }
        scored.append(rec)
        key = f"{row.get('benchmark')}_{row.get('config')}"
        if score == score:
            by_key.setdefault(key, []).append(score)
        if i == 1 or i % 50 == 0 or i == len(rows):
            print(f"      Faithfulness scored {i}/{len(rows)}", flush=True)

    summary: Dict[str, Any] = {}
    all_scores: List[float] = []
    for key, vals in sorted(by_key.items()):
        all_scores.extend(vals)
        summary[key] = {
            "n": len(vals),
            "mean_faithfulness": round(sum(vals) / len(vals), 2) if vals else None,
            "mean_hallucination_rate": round(100.0 - (sum(vals) / len(vals)), 2) if vals else None,
        }
    summary["_overall"] = {
        "n": len(all_scores),
        "mean_faithfulness": round(sum(all_scores) / len(all_scores), 2) if all_scores else None,
        "mean_hallucination_rate": (
            round(100.0 - (sum(all_scores) / len(all_scores)), 2) if all_scores else None
        ),
    }
    return {"summary": summary, "rows": scored}


def _save_predictions_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    import csv

    if not rows:
        return
    fields = [
        "model_name", "benchmark", "config", "question_id", "question",
        "choices_json", "gold_label", "prediction_text", "parsed_prediction",
        "correct", "rag_flag", "retrieved_context", "latency_s", "faithfulness_answer",
        "energy_joules_nvml", "gpu_power_watts_mean_nvml", "gpu_power_watts_peak_nvml",
        "gpu_energy_kwh_nvml", "gpu_util_pct_mean", "gpu_util_pct_peak",
        "vram_used_gb_mean", "vram_used_gb_peak", "vram_used_pct_peak",
        "cuda_max_allocated_gb", "ram_used_gb", "cpu_util_pct",
    ]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            out = dict(row)
            out["choices_json"] = json.dumps(row.get("choices") or [], ensure_ascii=False)
            w.writerow(out)

# ──────────────────────────────────────────────────────────────
# CUDA (MedGemma illegal-access poisons the device until restart)
# ──────────────────────────────────────────────────────────────
def _cuda_health_ok() -> Tuple[bool, Optional[str]]:
    if not torch.cuda.is_available():
        return True, None
    try:
        torch.cuda.set_device(0)
        torch.cuda.synchronize(0)
        probe = torch.zeros(1, device="cuda:0")
        del probe
        torch.cuda.synchronize(0)
        return True, None
    except Exception as exc:
        return False, str(exc)


def _safe_cuda_gc() -> None:
    if not torch.cuda.is_available():
        return
    try:
        gc.collect()
        torch.cuda.empty_cache()
    except Exception:
        pass


def _print_cuda_restart_help(where: str = "") -> None:
    prefix = f"{where}: " if where else ""
    print(f"\n{prefix}CUDA device is corrupted (usually from a prior MedGemma crash).")
    print("Fix: Kaggle menu → Session → Restart Session")
    print("Then run ONLY this script cell once — do not re-run earlier import cells first.")


# ──────────────────────────────────────────────────────────────
# POWER + HARDWARE (NVML / CUDA / RAM)
# ──────────────────────────────────────────────────────────────
class NvmlEnergyMeter:
    """Per-query GPU energy + hardware snapshot (util %, VRAM, power)."""

    def __init__(self, device_index: int = 0) -> None:
        import pynvml

        pynvml.nvmlInit()
        self._pynvml = pynvml
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        raw_name = pynvml.nvmlDeviceGetName(self.handle)
        self.gpu_name = raw_name.decode("utf-8") if isinstance(raw_name, bytes) else str(raw_name)
        self._supports_total_energy = self._probe_total_energy()
        self._e0_mj: Optional[int] = None
        self._t0: float = 0.0
        self._power_samples: List[float] = []
        self._util_samples: List[float] = []
        self._vram_used_samples: List[float] = []
        try:
            mem = pynvml.nvmlDeviceGetMemoryInfo(self.handle)
            self.vram_total_gb = round(float(mem.total) / (1024**3), 3)
        except Exception:
            self.vram_total_gb = None
        mode = "energy counter" if self._supports_total_energy else "power×time fallback"
        print(
            f"NVML meter: {self.gpu_name} | VRAM total={self.vram_total_gb} GB | {mode}"
        )

    def _probe_total_energy(self) -> bool:
        try:
            self._pynvml.nvmlDeviceGetTotalEnergyConsumption(self.handle)
            return True
        except self._pynvml.NVMLError:
            return False

    def _sync_cuda(self) -> None:
        try:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except Exception:
            pass

    def _read_energy_mj(self) -> Optional[int]:
        if not self._supports_total_energy:
            return None
        try:
            return int(self._pynvml.nvmlDeviceGetTotalEnergyConsumption(self.handle))
        except self._pynvml.NVMLError:
            return None

    def _read_power_w(self) -> Optional[float]:
        try:
            return float(self._pynvml.nvmlDeviceGetPowerUsage(self.handle)) / 1000.0
        except self._pynvml.NVMLError:
            return None

    def _read_util_pct(self) -> Optional[float]:
        try:
            u = self._pynvml.nvmlDeviceGetUtilizationRates(self.handle)
            return float(u.gpu)
        except self._pynvml.NVMLError:
            return None

    def _read_vram_used_gb(self) -> Optional[float]:
        try:
            mem = self._pynvml.nvmlDeviceGetMemoryInfo(self.handle)
            return float(mem.used) / (1024**3)
        except self._pynvml.NVMLError:
            return None

    def snapshot_hardware(self) -> Dict[str, Any]:
        """One-shot hardware snapshot (GPU + CUDA + system RAM)."""
        out: Dict[str, Any] = {
            "gpu_name": self.gpu_name,
            "vram_total_gb": self.vram_total_gb,
        }
        pw = self._read_power_w()
        util = self._read_util_pct()
        vram = self._read_vram_used_gb()
        if pw is not None:
            out["gpu_power_watts"] = round(pw, 2)
        if util is not None:
            out["gpu_util_pct"] = round(util, 1)
        if vram is not None:
            out["vram_used_gb"] = round(vram, 3)
            if self.vram_total_gb:
                out["vram_used_pct"] = round(100.0 * vram / self.vram_total_gb, 1)
        if torch.cuda.is_available():
            try:
                out["cuda_allocated_gb"] = round(torch.cuda.memory_allocated() / (1024**3), 3)
                out["cuda_reserved_gb"] = round(torch.cuda.memory_reserved() / (1024**3), 3)
                out["cuda_max_allocated_gb"] = round(
                    torch.cuda.max_memory_allocated() / (1024**3), 3
                )
            except Exception:
                pass
        try:
            import psutil

            vm = psutil.virtual_memory()
            out["ram_used_gb"] = round(vm.used / (1024**3), 3)
            out["ram_total_gb"] = round(vm.total / (1024**3), 3)
            out["ram_used_pct"] = round(vm.percent, 1)
            out["cpu_util_pct"] = round(psutil.cpu_percent(interval=0.0), 1)
        except Exception:
            pass
        return out

    def start(self) -> None:
        self._sync_cuda()
        self._e0_mj = self._read_energy_mj()
        self._t0 = time.perf_counter()
        self._power_samples = []
        self._util_samples = []
        self._vram_used_samples = []
        self.sample()

    def sample(self) -> None:
        pw = self._read_power_w()
        if pw is not None:
            self._power_samples.append(pw)
        util = self._read_util_pct()
        if util is not None:
            self._util_samples.append(util)
        vram = self._read_vram_used_gb()
        if vram is not None:
            self._vram_used_samples.append(vram)

    def stop(self) -> Dict[str, Any]:
        self._sync_cuda()
        self.sample()
        elapsed = max(time.perf_counter() - self._t0, 1e-9)
        energy_j: Optional[float] = None
        if self._supports_total_energy and self._e0_mj is not None:
            e1 = self._read_energy_mj()
            if e1 is not None and e1 >= self._e0_mj:
                energy_j = (e1 - self._e0_mj) / 1000.0
        if energy_j is None and self._power_samples:
            energy_j = (sum(self._power_samples) / len(self._power_samples)) * elapsed
        if energy_j is None:
            energy_j = 0.0
        out: Dict[str, Any] = {
            "energy_joules_nvml": round(energy_j, 6),
            "gpu_energy_kwh_nvml": round(energy_j / 3_600_000.0, 12),
            "gpu_name": self.gpu_name,
            "elapsed_s": round(elapsed, 4),
            "vram_total_gb": self.vram_total_gb,
        }
        if self._power_samples:
            out["gpu_power_watts_mean_nvml"] = round(
                sum(self._power_samples) / len(self._power_samples), 2
            )
            out["gpu_power_watts_peak_nvml"] = round(max(self._power_samples), 2)
        if self._util_samples:
            out["gpu_util_pct_mean"] = round(sum(self._util_samples) / len(self._util_samples), 1)
            out["gpu_util_pct_peak"] = round(max(self._util_samples), 1)
        if self._vram_used_samples:
            out["vram_used_gb_mean"] = round(
                sum(self._vram_used_samples) / len(self._vram_used_samples), 3
            )
            out["vram_used_gb_peak"] = round(max(self._vram_used_samples), 3)
            if self.vram_total_gb:
                out["vram_used_pct_peak"] = round(
                    100.0 * max(self._vram_used_samples) / self.vram_total_gb, 1
                )
        if torch.cuda.is_available():
            try:
                out["cuda_allocated_gb"] = round(torch.cuda.memory_allocated() / (1024**3), 3)
                out["cuda_reserved_gb"] = round(torch.cuda.memory_reserved() / (1024**3), 3)
                out["cuda_max_allocated_gb"] = round(
                    torch.cuda.max_memory_allocated() / (1024**3), 3
                )
            except Exception:
                pass
        try:
            import psutil

            vm = psutil.virtual_memory()
            out["ram_used_gb"] = round(vm.used / (1024**3), 3)
            out["ram_used_pct"] = round(vm.percent, 1)
            out["cpu_util_pct"] = round(psutil.cpu_percent(interval=0.0), 1)
        except Exception:
            pass
        return out

    def shutdown(self) -> None:
        try:
            self._pynvml.nvmlShutdown()
        except Exception:
            pass


def _init_power_meter() -> Optional[NvmlEnergyMeter]:
    if not MEASURE_POWER and not MEASURE_HARDWARE:
        return None
    try:
        return NvmlEnergyMeter(0)
    except Exception as exc:
        print(f"NVML meter unavailable ({exc}); continuing without GPU hardware metrics.")
        print("  Tip: pip install nvidia-ml-py / pynvml (usually preinstalled on Kaggle).")
        return None


def _aggregate_power(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate Joules / mean Watts per config and overall."""
    by_key: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        ej = row.get("energy_joules_nvml")
        if ej is None:
            continue
        key = f"{row.get('benchmark')}_{row.get('config')}"
        by_key.setdefault(key, []).append(row)
    summary: Dict[str, Any] = {}
    all_j: List[float] = []
    all_w: List[float] = []
    for key, items in sorted(by_key.items()):
        js = [float(r["energy_joules_nvml"]) for r in items]
        ws = [
            float(r["gpu_power_watts_mean_nvml"])
            for r in items
            if r.get("gpu_power_watts_mean_nvml") is not None
        ]
        all_j.extend(js)
        all_w.extend(ws)
        total_j = sum(js)
        summary[key] = {
            "n": len(js),
            "energy_joules_total": round(total_j, 4),
            "energy_joules_mean": round(total_j / len(js), 4) if js else None,
            "gpu_energy_kwh_total": round(total_j / 3_600_000.0, 9),
            "gpu_power_watts_mean": round(sum(ws) / len(ws), 2) if ws else None,
        }
    if all_j:
        total_j = sum(all_j)
        summary["_overall"] = {
            "n": len(all_j),
            "energy_joules_total": round(total_j, 4),
            "energy_joules_mean": round(total_j / len(all_j), 4),
            "gpu_energy_kwh_total": round(total_j / 3_600_000.0, 9),
            "gpu_power_watts_mean": round(sum(all_w) / len(all_w), 2) if all_w else None,
        }
    return summary


def _mean(vals: List[float]) -> Optional[float]:
    return round(sum(vals) / len(vals), 3) if vals else None


def _peak(vals: List[float]) -> Optional[float]:
    return round(max(vals), 3) if vals else None


def _aggregate_hardware(rows: List[Dict[str, Any]], *, static: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Aggregate GPU util / VRAM / RAM peaks and means."""
    by_key: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        if row.get("gpu_util_pct_mean") is None and row.get("vram_used_gb_peak") is None:
            continue
        key = f"{row.get('benchmark')}_{row.get('config')}"
        by_key.setdefault(key, []).append(row)

    def _pack(items: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "n": len(items),
            "gpu_util_pct_mean": _mean(
                [float(r["gpu_util_pct_mean"]) for r in items if r.get("gpu_util_pct_mean") is not None]
            ),
            "gpu_util_pct_peak": _peak(
                [float(r["gpu_util_pct_peak"]) for r in items if r.get("gpu_util_pct_peak") is not None]
            ),
            "vram_used_gb_mean": _mean(
                [float(r["vram_used_gb_mean"]) for r in items if r.get("vram_used_gb_mean") is not None]
            ),
            "vram_used_gb_peak": _peak(
                [float(r["vram_used_gb_peak"]) for r in items if r.get("vram_used_gb_peak") is not None]
            ),
            "vram_used_pct_peak": _peak(
                [float(r["vram_used_pct_peak"]) for r in items if r.get("vram_used_pct_peak") is not None]
            ),
            "cuda_max_allocated_gb_peak": _peak(
                [
                    float(r["cuda_max_allocated_gb"])
                    for r in items
                    if r.get("cuda_max_allocated_gb") is not None
                ]
            ),
            "gpu_power_watts_mean": _mean(
                [
                    float(r["gpu_power_watts_mean_nvml"])
                    for r in items
                    if r.get("gpu_power_watts_mean_nvml") is not None
                ]
            ),
            "gpu_power_watts_peak": _peak(
                [
                    float(r["gpu_power_watts_peak_nvml"])
                    for r in items
                    if r.get("gpu_power_watts_peak_nvml") is not None
                ]
            ),
            "ram_used_gb_peak": _peak(
                [float(r["ram_used_gb"]) for r in items if r.get("ram_used_gb") is not None]
            ),
            "cpu_util_pct_mean": _mean(
                [float(r["cpu_util_pct"]) for r in items if r.get("cpu_util_pct") is not None]
            ),
        }

    summary: Dict[str, Any] = {}
    all_rows: List[Dict[str, Any]] = []
    for key, items in sorted(by_key.items()):
        summary[key] = _pack(items)
        all_rows.extend(items)
    if all_rows:
        summary["_overall"] = _pack(all_rows)
    if static:
        summary["_static"] = static
    return summary


def _print_hardware_snapshot(label: str, snap: Dict[str, Any]) -> None:
    parts = [label]
    if snap.get("gpu_name"):
        parts.append(str(snap["gpu_name"]))
    if snap.get("vram_used_gb") is not None:
        tot = snap.get("vram_total_gb")
        pct = snap.get("vram_used_pct")
        parts.append(
            f"VRAM {snap['vram_used_gb']:.2f}/{tot} GB ({pct}%)" if tot else f"VRAM {snap['vram_used_gb']:.2f} GB"
        )
    if snap.get("cuda_allocated_gb") is not None:
        parts.append(
            f"CUDA alloc {snap['cuda_allocated_gb']:.2f} GB "
            f"(peak {snap.get('cuda_max_allocated_gb')} GB)"
        )
    if snap.get("gpu_util_pct") is not None:
        parts.append(f"GPU util {snap['gpu_util_pct']}%")
    if snap.get("gpu_power_watts") is not None:
        parts.append(f"{snap['gpu_power_watts']} W")
    if snap.get("ram_used_gb") is not None:
        parts.append(f"RAM {snap['ram_used_gb']:.1f}/{snap.get('ram_total_gb')} GB ({snap.get('ram_used_pct')}%)")
    if snap.get("cpu_util_pct") is not None:
        parts.append(f"CPU {snap['cpu_util_pct']}%")
    print(" | ".join(parts))


# ──────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────
def run_model_test() -> Optional[Dict[str, Any]]:
    print(f"\n{'=' * 80}")
    print(f"Running benchmark for: {MODEL_ID}")
    print(f"{'=' * 80}")
    caps = ", ".join(f"{k}={v}" for k, v in DATASET_MAX_ITEMS.items())
    unique_items = sum(DATASET_MAX_ITEMS.values())
    total_queries = unique_items * 2  # norag + rag
    print(
        f"Plan: {caps} ({unique_items} items) "
        f"-> {total_queries} total inferences (6 configs)"
    )
    print(f"Power metering: {'ON' if MEASURE_POWER else 'OFF'}")
    print(f"Hardware metering: {'ON' if MEASURE_HARDWARE else 'OFF'}")
    print(
        f"Faithfulness: {'ON' if RUN_FAITHFULNESS else 'OFF'}"
        f"{' (RAG only)' if RUN_FAITHFULNESS and FAITHFULNESS_RAG_ONLY else ''}"
    )

    gc.collect()
    if torch.cuda.is_available():
        cuda_ok, cuda_err = _cuda_health_ok()
        if not cuda_ok:
            print(f"GPU: {torch.cuda.get_device_name(0)} (cuda:0)")
            print(f"CUDA health check failed: {cuda_err}")
            _print_cuda_restart_help()
            return None
        print(f"GPU: {torch.cuda.get_device_name(0)} (using cuda:0 only)")
        _safe_cuda_gc()

    try:
        print(f"Loading model (max_seq_len={MAX_SEQ_LEN})...")
        load_kw: Dict[str, Any] = {
            "model_name": MODEL_ID,
            "max_seq_length": MAX_SEQ_LEN,
            "load_in_4bit": True,
        }
        if "bnb-4bit" in MODEL_ID.lower() or "unsloth/" in MODEL_ID.lower():
            load_kw["dtype"] = None
        else:
            load_kw["dtype"] = torch.float16
        model, tokenizer = FastLanguageModel.from_pretrained(**load_kw)
        FastLanguageModel.for_inference(model)
        _patch_generation_config(model)
        enc_tok = _text_tokenizer(tokenizer)
        for tok in (tokenizer, enc_tok):
            if getattr(tok, "pad_token_id", None) is None and getattr(tok, "eos_token_id", None) is not None:
                tok.pad_token = tok.eos_token
        print("Model loaded successfully")
        if _is_gemma_family(_tokenizer_model_name(enc_tok)):
            sample = _format_for_model(tokenizer, "Reply with only the single letter: A")
            print(f"Gemma chat sample: {sample[:120]!r}")
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            except Exception:
                pass
            alloc = torch.cuda.memory_allocated() / 1e9
            res = torch.cuda.memory_reserved() / 1e9
            print(f"VRAM: {alloc:.2f} GB allocated, {res:.2f} GB reserved")
        print("GPU warmup...", end=" ", flush=True)
        _t0 = time.perf_counter()
        generate_answer(model, tokenizer, "Reply with only the single letter: A", 4)
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
        print(f"done ({time.perf_counter() - _t0:.1f}s)")
    except Exception as exc:
        err = str(exc).lower()
        print(f"Failed to load model: {exc}")
        if "illegal memory access" in err or "cuda error" in err or "acceleratorerror" in err:
            _print_cuda_restart_help("During model load/warmup")
        import traceback

        traceback.print_exc()
        return None

    results: Dict[str, Any] = {}
    prediction_rows: List[Dict[str, Any]] = []
    power_meter = _init_power_meter()
    hardware_static: Dict[str, Any] = {}
    if power_meter and MEASURE_HARDWARE:
        hardware_static = power_meter.snapshot_hardware()
        _print_hardware_snapshot("Hardware after model load", hardware_static)
    _reset_rag_state()
    rag_ok = _init_rag() if USE_RAG else False
    if USE_RAG and REQUIRE_RAG and not rag_ok:
        print("\nAborting: REQUIRE_RAG=True but RAG failed. Run preflight_rag() to debug.")
        if power_meter:
            power_meter.shutdown()
        return None
    if rag_ok:
        probe = get_rag_context("diabetes insulin treatment", "medqa")
        print(f"  RAG probe (primary): {'OK' if probe else 'EMPTY'} ({len(probe or '')} chars)")
        if _rag_gold_ready:
            gprobe = get_rag_context("Does metformin reduce mortality?", "pubmedqa")
            print(f"  RAG probe (gold):    {'OK' if gprobe else 'EMPTY'} ({len(gprobe or '')} chars)")
    if power_meter and MEASURE_HARDWARE:
        _print_hardware_snapshot("Hardware after RAG init", power_meter.snapshot_hardware())

    print(f"\nBenchmark datasets -> {DATASET_CACHE_DIR} (HF download on first run; Internet ON)")
    for dataset_name in ["medqa", "pubmedqa", "mmlu_med"]:
        print(f"\nEvaluating: {dataset_name.upper()}")
        max_items = DATASET_MAX_ITEMS.get(dataset_name, 34)
        items, labels = load_dataset_items(dataset_name, max_items)
        if not items:
            print("   No items to evaluate, skipping")
            continue

        gen_tokens = PUBMEDQA_MAX_NEW_TOKENS if dataset_name == "pubmedqa" else MCQ_MAX_NEW_TOKENS

        for config in ["norag", "rag"]:
            print(f"\n   Config: {config.upper()}")
            if config == "rag" and not _rag_init_done:
                print("   Skipping RAG (index unavailable — attach dataset & restart session)")
                continue

            print(f"   Running {len(items)} queries (~{gen_tokens} tokens each)...")
            start_time = time.time()
            predictions: List[str] = []
            latencies: List[float] = []
            energy_js: List[float] = []
            power_ws: List[float] = []
            util_peaks: List[float] = []
            vram_peaks: List[float] = []

            for i, item in enumerate(items, start=1):
                rag_ctx = None
                if config == "rag":
                    rag_ctx = get_rag_context(item["question"], dataset_name)
                    if rag_ctx is None:
                        print(f"      Falling back to No-RAG at item {i}")

                prompt = build_prompt(item, dataset_name, use_rag=(config == "rag"), rag_context=rag_ctx)
                power_stats: Dict[str, Any] = {}
                try:
                    if power_meter:
                        power_meter.start()
                    pred_text, gen_time = generate_answer(model, tokenizer, prompt, gen_tokens)
                    if power_meter:
                        power_stats = power_meter.stop()

                    if i <= 3:
                        print(f"      [DEBUG] Dataset={dataset_name}, Config={config}, i={i}")
                        print(f"      [DEBUG] Prompt (truncated): {prompt[:200]}...")
                        print(f"      [DEBUG] Output: {pred_text}")
                        if power_stats:
                            print(
                                f"      [DEBUG] Power: {power_stats.get('gpu_power_watts_mean_nvml')} W | "
                                f"{power_stats.get('energy_joules_nvml')} J | "
                                f"GPU util peak {power_stats.get('gpu_util_pct_peak')}% | "
                                f"VRAM peak {power_stats.get('vram_used_gb_peak')} GB"
                            )

                    predictions.append(pred_text)
                    latencies.append(gen_time)
                except Exception as exc:
                    print(f"      Error at item {i}: {exc}")
                    print(f"      Prompt (truncated): {prompt[:300]}...")
                    pred_text = ""
                    gen_time = 0.0
                    predictions.append("")
                    latencies.append(0.0)
                    if power_meter:
                        try:
                            power_stats = power_meter.stop()
                        except Exception:
                            power_stats = {}

                gold = labels[i - 1] if i - 1 < len(labels) else ""
                parsed = _parse_prediction(pred_text, dataset_name)
                faith_ctx = _faithfulness_context(
                    item, dataset_name, use_rag=(config == "rag"), rag_context=rag_ctx
                )
                row = {
                    "model_name": MODEL_ID,
                    "benchmark": dataset_name,
                    "config": config,
                    "question_id": str(item.get("id") or item.get("pubid") or i),
                    "question": item.get("question", ""),
                    "choices": item.get("choices") or [],
                    "gold_label": gold,
                    "prediction_text": pred_text,
                    "parsed_prediction": parsed,
                    "correct": _is_correct(pred_text, gold, dataset_name),
                    "rag_flag": config == "rag",
                    "retrieved_context": faith_ctx,
                    "latency_s": round(gen_time, 4),
                    "faithfulness_answer": _faithfulness_answer_text(
                        item, pred_text, parsed, dataset_name
                    ),
                }
                if power_stats:
                    for k in (
                        "energy_joules_nvml",
                        "gpu_energy_kwh_nvml",
                        "gpu_power_watts_mean_nvml",
                        "gpu_power_watts_peak_nvml",
                        "gpu_util_pct_mean",
                        "gpu_util_pct_peak",
                        "vram_used_gb_mean",
                        "vram_used_gb_peak",
                        "vram_used_pct_peak",
                        "vram_total_gb",
                        "cuda_allocated_gb",
                        "cuda_reserved_gb",
                        "cuda_max_allocated_gb",
                        "ram_used_gb",
                        "ram_used_pct",
                        "cpu_util_pct",
                    ):
                        if k in power_stats:
                            row[k] = power_stats[k]
                    if power_stats.get("energy_joules_nvml") is not None:
                        energy_js.append(float(power_stats["energy_joules_nvml"]))
                    if power_stats.get("gpu_power_watts_mean_nvml") is not None:
                        power_ws.append(float(power_stats["gpu_power_watts_mean_nvml"]))
                    if power_stats.get("gpu_util_pct_peak") is not None:
                        util_peaks.append(float(power_stats["gpu_util_pct_peak"]))
                    if power_stats.get("vram_used_gb_peak") is not None:
                        vram_peaks.append(float(power_stats["vram_used_gb_peak"]))
                prediction_rows.append(row)

                if i == 1:
                    eta = gen_time * len(items)
                    print(f"      Item 1/{len(items)} done in {gen_time:.1f}s (est. total ~{eta/60:.0f} min)")
                elif i % 25 == 0 or i == len(items):
                    avg_lat = sum(latencies) / len(latencies) if latencies else 0.0
                    msg = f"      Processed {i}/{len(items)} | Avg latency: {avg_lat:.2f}s"
                    if energy_js:
                        msg += f" | Avg energy: {sum(energy_js)/len(energy_js):.2f} J"
                    if power_ws:
                        msg += f" | Avg power: {sum(power_ws)/len(power_ws):.1f} W"
                    if util_peaks:
                        msg += f" | Peak GPU util: {max(util_peaks):.0f}%"
                    if vram_peaks:
                        msg += f" | Peak VRAM: {max(vram_peaks):.2f} GB"
                    print(msg)

            accuracy = calculate_accuracy(predictions, labels)
            mean_latency = sum(latencies) / len(latencies) if latencies else 0.0
            total_time = time.time() - start_time
            result_key = f"{dataset_name}_{config}"
            results[result_key] = {
                "n_items": len(items),
                "accuracy": round(accuracy, 4),
                "mean_latency_s": round(mean_latency, 4),
                "total_time_s": round(total_time, 2),
            }
            if energy_js:
                total_j = sum(energy_js)
                results[result_key].update(
                    {
                        "energy_joules_total": round(total_j, 4),
                        "energy_joules_mean": round(total_j / len(energy_js), 4),
                        "gpu_energy_kwh_total": round(total_j / 3_600_000.0, 9),
                        "gpu_power_watts_mean": round(sum(power_ws) / len(power_ws), 2) if power_ws else None,
                    }
                )
            if util_peaks:
                results[result_key]["gpu_util_pct_peak"] = round(max(util_peaks), 1)
                results[result_key]["gpu_util_pct_mean"] = round(sum(util_peaks) / len(util_peaks), 1)
            if vram_peaks:
                results[result_key]["vram_used_gb_peak"] = round(max(vram_peaks), 3)
            power_note = ""
            if energy_js:
                power_note = (
                    f" | Energy={results[result_key]['energy_joules_mean']:.2f} J/q "
                    f"({results[result_key]['energy_joules_total']:.1f} J total)"
                )
                if power_ws:
                    power_note += f" | Power={results[result_key]['gpu_power_watts_mean']:.1f} W"
            if util_peaks:
                power_note += f" | GPU util peak={max(util_peaks):.0f}%"
            if vram_peaks:
                power_note += f" | VRAM peak={max(vram_peaks):.2f} GB"
            print(
                f"   {result_key}: Accuracy={accuracy:.2%} | "
                f"Latency={mean_latency:.3f}s/query{power_note}"
            )

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model_slug = MODEL_ID.replace("/", "_")
    pred_jsonl = os.path.join(OUTPUT_DIR, f"{model_slug}_predictions.jsonl")
    pred_csv = os.path.join(OUTPUT_DIR, f"{model_slug}_predictions.csv")
    with open(pred_jsonl, "w", encoding="utf-8") as f:
        for row in prediction_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    _save_predictions_csv(pred_csv, prediction_rows)
    print(f"\nPredictions saved: {pred_jsonl} ({len(prediction_rows)} rows)")
    print(f"Predictions CSV:   {pred_csv}")

    if MEASURE_POWER and prediction_rows:
        power_summary = _aggregate_power(prediction_rows)
        results["power"] = power_summary
        power_path = os.path.join(OUTPUT_DIR, f"{model_slug}_power.json")
        with open(power_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "model": MODEL_ID,
                    "n_queries": len(prediction_rows),
                    "summary": power_summary,
                    "rows": [
                        {
                            "benchmark": r.get("benchmark"),
                            "config": r.get("config"),
                            "question_id": r.get("question_id"),
                            "latency_s": r.get("latency_s"),
                            "energy_joules_nvml": r.get("energy_joules_nvml"),
                            "gpu_power_watts_mean_nvml": r.get("gpu_power_watts_mean_nvml"),
                            "gpu_energy_kwh_nvml": r.get("gpu_energy_kwh_nvml"),
                        }
                        for r in prediction_rows
                        if r.get("energy_joules_nvml") is not None
                    ],
                },
                f,
                indent=2,
            )
        print(f"\n{'=' * 80}")
        print("POWER / ENERGY SUMMARY (NVML)")
        print(f"{'=' * 80}")
        print(f"Power report: {power_path}")
        for key, val in power_summary.items():
            if key == "_overall":
                continue
            print(
                f"   {key}: n={val.get('n')} | "
                f"{val.get('energy_joules_mean')} J/q | "
                f"{val.get('energy_joules_total')} J total | "
                f"{val.get('gpu_power_watts_mean')} W mean"
            )
        ov = power_summary.get("_overall") or {}
        if ov:
            print(
                f"   OVERALL: n={ov.get('n')} | "
                f"{ov.get('energy_joules_mean')} J/q | "
                f"{ov.get('energy_joules_total')} J total | "
                f"{ov.get('gpu_energy_kwh_total')} kWh | "
                f"{ov.get('gpu_power_watts_mean')} W mean"
            )

    if MEASURE_HARDWARE and prediction_rows:
        hw_summary = _aggregate_hardware(prediction_rows, static=hardware_static or None)
        results["hardware"] = hw_summary
        hw_path = os.path.join(OUTPUT_DIR, f"{model_slug}_hardware.json")
        with open(hw_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "model": MODEL_ID,
                    "n_queries": len(prediction_rows),
                    "summary": hw_summary,
                    "after_model_load": hardware_static,
                    "rows": [
                        {
                            "benchmark": r.get("benchmark"),
                            "config": r.get("config"),
                            "question_id": r.get("question_id"),
                            "gpu_util_pct_mean": r.get("gpu_util_pct_mean"),
                            "gpu_util_pct_peak": r.get("gpu_util_pct_peak"),
                            "vram_used_gb_mean": r.get("vram_used_gb_mean"),
                            "vram_used_gb_peak": r.get("vram_used_gb_peak"),
                            "vram_used_pct_peak": r.get("vram_used_pct_peak"),
                            "cuda_max_allocated_gb": r.get("cuda_max_allocated_gb"),
                            "gpu_power_watts_mean_nvml": r.get("gpu_power_watts_mean_nvml"),
                            "gpu_power_watts_peak_nvml": r.get("gpu_power_watts_peak_nvml"),
                            "ram_used_gb": r.get("ram_used_gb"),
                            "cpu_util_pct": r.get("cpu_util_pct"),
                        }
                        for r in prediction_rows
                        if r.get("vram_used_gb_peak") is not None or r.get("gpu_util_pct_peak") is not None
                    ],
                },
                f,
                indent=2,
            )
        print(f"\n{'=' * 80}")
        print("HARDWARE USAGE SUMMARY")
        print(f"{'=' * 80}")
        print(f"Hardware report: {hw_path}")
        for key, val in hw_summary.items():
            if key.startswith("_"):
                continue
            print(
                f"   {key}: GPU util mean/peak={val.get('gpu_util_pct_mean')}/{val.get('gpu_util_pct_peak')}% | "
                f"VRAM peak={val.get('vram_used_gb_peak')} GB ({val.get('vram_used_pct_peak')}%) | "
                f"CUDA peak={val.get('cuda_max_allocated_gb_peak')} GB | "
                f"Power mean/peak={val.get('gpu_power_watts_mean')}/{val.get('gpu_power_watts_peak')} W"
            )
        ov = hw_summary.get("_overall") or {}
        if ov:
            print(
                f"   OVERALL: GPU util mean/peak={ov.get('gpu_util_pct_mean')}/{ov.get('gpu_util_pct_peak')}% | "
                f"VRAM peak={ov.get('vram_used_gb_peak')} GB ({ov.get('vram_used_pct_peak')}%) | "
                f"CUDA peak={ov.get('cuda_max_allocated_gb_peak')} GB | "
                f"RAM peak={ov.get('ram_used_gb_peak')} GB | "
                f"Power mean/peak={ov.get('gpu_power_watts_mean')}/{ov.get('gpu_power_watts_peak')} W"
            )
        if power_meter:
            _print_hardware_snapshot("Hardware at end", power_meter.snapshot_hardware())

    if RUN_FAITHFULNESS and prediction_rows:
        print(f"\n{'=' * 80}")
        print("FAITHFULNESS SCORING (local judge = same loaded model)")
        print(f"{'=' * 80}")
        faith_payload = score_faithfulness_rows(model, tokenizer, prediction_rows)
        results["faithfulness"] = faith_payload["summary"]
        faith_path = os.path.join(OUTPUT_DIR, f"{model_slug}_faithfulness.json")
        with open(faith_path, "w", encoding="utf-8") as f:
            json.dump(faith_payload, f, indent=2, ensure_ascii=False)
        print(f"Faithfulness saved: {faith_path}")
        for key, val in faith_payload["summary"].items():
            if key == "_overall":
                continue
            print(
                f"   {key}: n={val.get('n')} | "
                f"faithfulness={val.get('mean_faithfulness')} | "
                f"hallucination_rate={val.get('mean_hallucination_rate')}"
            )
        ov = faith_payload["summary"].get("_overall") or {}
        print(
            f"   OVERALL: n={ov.get('n')} | "
            f"faithfulness={ov.get('mean_faithfulness')} | "
            f"hallucination_rate={ov.get('mean_hallucination_rate')}"
        )

    out_path = os.path.join(OUTPUT_DIR, f"{model_slug}_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {out_path}")

    if power_meter:
        power_meter.shutdown()
    del model, tokenizer
    gc.collect()
    _safe_cuda_gc()
    print("Memory cleaned")
    return results


if __name__ == "__main__":
    # Jupyter/Kaggle cells also use __name__ == "__main__".
    if RUN_RETRIEVAL_ONLY:
        if "run_retrieval_metrics_test" not in globals():
            raise RuntimeError(
                "run_retrieval_metrics_test is not defined. Paste the ENTIRE file into one cell."
            )
        res = run_retrieval_metrics_test()
    else:
        if "run_model_test" not in globals():
            raise RuntimeError(
                "run_model_test is not defined. Paste the ENTIRE kaggle_standalone_one_model.py "
                "into one cell (must include 'def run_model_test')."
            )
        res = run_model_test()
    print("\n" + "=" * 80)
    print("FINAL SUMMARY")
    print("=" * 80)
    if not res:
        print("(no results — setup failed)")
    else:
        for key, val in res.items():
            print(f"{key}: {val}")
