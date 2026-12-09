#!/usr/bin/env python3
"""
Production benchmark orchestrator for NVIDIA L4 (Vast.ai / single-GPU).

Runs 8 models × 2 configs (NoRAG / RAG) × 3 datasets = 48 jobs with:
  - Per-query latency_seconds in predictions CSV
  - NVML GPU energy (pynvml) per query
  - Unsloth 4-bit loading when available (bitsandbytes fallback via real_model_runner)
  - Paper RAG corpus: chunks_paper_556.jsonl + index_paper_556.faiss, RAG_TOP_K=3

Usage (on Vast.ai instance after cloning repo + setting HF_TOKEN):
  cd GreenPaper_Kaggle_Benchmarks
  pip install -r requirements_vast_l4.txt
  pip install unsloth xformers accelerate   # recommended on L4 (~1.5-2x vs bitsandbytes)
  export USE_UNSLOTH=1                      # default; set USE_UNSLOTH=0 to force bnb fallback
  python run_vast_l4_benchmarks.py --output_dir ./vast_results --seed 42 --max_items 1000
  # Default: 1000 questions TOTAL per model (NoRAG+RAG, all datasets) → ~167×6 jobs.
  # Per-config ~1000 (NoRAG ~1000 + RAG ~1000 ≈ 2000/model): --max_items_per_config
  # Legacy 1000 per dataset per config (6000/model): --max_items_per_config --max_items_per_dataset

Resume: re-run the same command; completed CSVs are skipped unless --force.

Smoke test (cheap preflight before full 1000-q campaign):
  python run_vast_l4_benchmarks.py --smoke_test

Skip MedGemma if HF approval pending:
  python run_vast_l4_benchmarks.py --exclude_models MedGemma4B

Minimum Vast container disk: MediPhi ~40GB; 7B models ~80GB (24GB disk CANNOT fit Meerkat).
One model at a time: ./vast_one_model.sh Meerkat7B

Disk on Vast: each 7B download needs ~30GB free (full safetensors before 4-bit).
Default --prune_hf_cache removes completed models; HF cache auto-uses /workspace/hf_cache
when that volume has more free space than /.
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import random
import re
import shutil
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Paths & imports from existing codebase
# ---------------------------------------------------------------------------
def _resolve_script_dir() -> Path:
    """Notebook-safe: ``__file__`` is undefined when pasted into a Kaggle cell."""
    try:
        here = Path(__file__).resolve().parent
        if (here / "eval_benchmarks.py").is_file():
            return here
    except NameError:
        pass
    # Prefer folders that actually contain eval_benchmarks.py
    candidates = [
        Path("/kaggle/working/Green-AI/GreenPaper_Kaggle_Benchmarks"),
        Path("/kaggle/working/GreenPaper_Kaggle_Benchmarks"),
        Path("/kaggle/working"),
        Path.cwd(),
    ]
    kin = Path("/kaggle/input")
    if kin.is_dir():
        for p in kin.rglob("eval_benchmarks.py"):
            candidates.insert(0, p.parent)
    for cand in candidates:
        try:
            p = cand.resolve()
        except OSError:
            continue
        if (p / "eval_benchmarks.py").is_file():
            return p
    for cand in candidates:
        try:
            p = cand.resolve()
        except OSError:
            continue
        if (p / "run_vast_l4_benchmarks.py").is_file() or (p / "real_model_runner.py").is_file():
            return p
    return Path.cwd().resolve()


SCRIPT_DIR = _resolve_script_dir()
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


def ensure_eval_benchmarks_on_path() -> Path:
    """
    Make ``import eval_benchmarks`` work on Kaggle.

    Pasting only ``run_vast_l4_benchmarks.py`` is not enough — you also need
    ``eval_benchmarks.py`` (+ helpers it unpacks) on disk.
    """
    global SCRIPT_DIR
    # Refresh discovery (notebook may upload files after first import)
    found = _resolve_script_dir()
    SCRIPT_DIR = found
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    # Also always search /kaggle/working
    for extra in (Path("/kaggle/working"), Path.cwd()):
        try:
            ep = str(extra.resolve())
        except OSError:
            continue
        if ep not in sys.path:
            sys.path.insert(0, ep)

    try:
        import eval_benchmarks  # noqa: F401

        root = Path(getattr(eval_benchmarks, "__file__", str(SCRIPT_DIR))).resolve().parent
        return root
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Missing eval_benchmarks.py — run_vast_l4_benchmarks alone is not enough.\n\n"
            "Fix on Kaggle (pick ONE):\n"
            "  A) Clone the repo:\n"
            "       !git clone https://github.com/SifatAli008/Green-AI.git /kaggle/working/Green-AI\n"
            "       import sys\n"
            "       sys.path.insert(0, '/kaggle/working/Green-AI/GreenPaper_Kaggle_Benchmarks')\n"
            "       from run_vast_l4_benchmarks import kaggle_go\n"
            "       kaggle_go(models='MediPhi', smoke=True)\n\n"
            "  B) Upload these files into /kaggle/working/ (or Add Dataset with the folder):\n"
            "       eval_benchmarks.py\n"
            "       run_vast_l4_benchmarks.py\n"
            "       (optional) real_model_runner.py — or let eval_benchmarks unpack helpers)\n"
            "     Then:\n"
            "       import sys\n"
            "       sys.path.insert(0, '/kaggle/working')\n"
            "       from run_vast_l4_benchmarks import kaggle_go\n"
            "       kaggle_go(models='MediPhi', smoke=True)\n"
        ) from exc


os.environ.setdefault("GP_BENCH_TQDM", "1")
os.environ.setdefault("RAG_REPAIR_PROMPT", "1")
os.environ.setdefault("RAG_TOP_K", "3")
os.environ.setdefault("RAG_CONTEXT_MAX_CHARS", "4500")
os.environ.setdefault("USE_UNSLOTH", "1")

LOGGER = logging.getLogger("vast_l4")

MCQ_BENCHMARKS = frozenset({"medqa", "mmlu_med", "medmcqa", "custom_mcq"})

MEDICAL_SLMS: List[Dict[str, str]] = [
    {"id": "microsoft/MediPhi-Instruct", "short": "MediPhi", "family": "slm"},
    {"id": "google/medgemma-4b-it", "short": "MedGemma4B", "family": "slm"},
    {"id": "dmis-lab/meerkat-7b-v1.0", "short": "Meerkat7B", "family": "slm"},
    {"id": "BioMistral/BioMistral-7B-DARE", "short": "BioMistral7B", "family": "slm"},
    {"id": "internistai/base-7b-v0.2", "short": "Internist7B", "family": "slm"},
]

GENERAL_LLMS: List[Dict[str, str]] = [
    {"id": "mistralai/Mistral-7B-Instruct-v0.3", "short": "Mistral7B", "family": "llm"},
    {"id": "meta-llama/Llama-3.1-8B-Instruct", "short": "Llama31_8B", "family": "llm"},
    {"id": "google/gemma-2-9b-it", "short": "Gemma2_9B", "family": "llm"},
]

# Paper / legacy 8-model campaign (default --model_set paper8)
ALL_MODELS = MEDICAL_SLMS + GENERAL_LLMS

# Extended 15-model research shortlist: 5 general LLMs + 10 medical SLMs
# (see research_shortlist_15_models.md)
RESEARCH_15_MODELS: List[Dict[str, str]] = [
    # --- 5 general LLMs ---
    {"id": "meta-llama/Llama-3.1-8B-Instruct", "short": "Llama31_8B", "family": "llm"},
    {"id": "mistralai/Mistral-7B-Instruct-v0.3", "short": "Mistral7B", "family": "llm"},
    {"id": "google/gemma-2-9b-it", "short": "Gemma2_9B", "family": "llm"},
    {"id": "Qwen/Qwen2.5-7B-Instruct", "short": "Qwen25_7B", "family": "llm"},
    {"id": "meta-llama/Llama-3.2-3B-Instruct", "short": "Llama32_3B", "family": "llm"},
    # --- 10 medical SLMs ---
    {"id": "internistai/base-7b-v0.2", "short": "Internist7B", "family": "slm"},
    {"id": "microsoft/MediPhi-Instruct", "short": "MediPhi", "family": "slm"},
    {"id": "google/medgemma-4b-it", "short": "MedGemma4B", "family": "slm"},
    {"id": "google/medgemma-1.5-4b-it", "short": "MedGemma15_4B", "family": "slm"},
    {"id": "dmis-lab/meerkat-7b-v1.0", "short": "Meerkat7B", "family": "slm"},
    {"id": "dmis-lab/llama-3-meerkat-8b-v1.0", "short": "Meerkat8B", "family": "slm"},
    {"id": "BioMistral/BioMistral-7B-DARE", "short": "BioMistral7B", "family": "slm"},
    {"id": "aaditya/Llama3-OpenBioLLM-8B", "short": "OpenBioLLM8B", "family": "slm"},
    {"id": "HPAI-BSC/Qwen2.5-Aloe-Beta-7B", "short": "AloeBeta7B", "family": "slm"},
    {"id": "m42-health/Llama3.1-Med42-v2-8B", "short": "Med42v2_8B", "family": "slm"},
]

# Hub models that require HF_TOKEN + access approval (401 without it).
GATED_MODEL_MARKERS: Tuple[str, ...] = (
    "meta-llama/",
    "google/gemma",
    "google/medgemma",
)

DATASETS: List[Dict[str, str]] = [
    {"name": "medqa", "label": "MedQA-USMLE"},
    {"name": "pubmedqa", "label": "PubMedQA"},
    {"name": "mmlu_med", "label": "MMLU-Medical"},
]

# Runnable eval benchmarks today (CareQA / Medbullets / MedQuAD not wired yet)
DATASETS_N100: List[Dict[str, str]] = [
    {"name": "medqa", "label": "MedQA-USMLE"},
    {"name": "pubmedqa", "label": "PubMedQA"},
    {"name": "mmlu_med", "label": "MMLU-Medical"},
    {"name": "medmcqa", "label": "MedMCQA"},
]

CONFIGS: List[Dict[str, Any]] = [
    {"name": "NoRAG", "use_rag": False},
    {"name": "RAG", "use_rag": True},
]

VAST_L4_DEPS = (
    "torch",
    "transformers>=4.43.0,<5",
    "accelerate>=0.26.0",
    "bitsandbytes>=0.46.1",
    "sentence-transformers>=2.2.2",
    "faiss-cpu",
    "datasets",
    "huggingface-hub>=0.23.0",
    "safetensors>=0.4.0",
    "pynvml",
    "tqdm",
    "numpy",
    "scipy",
)


@dataclass
class JobSpec:
    model: Dict[str, str]
    dataset: str
    dataset_label: str
    config_name: str
    use_rag: bool
    output_prefix: str
    max_items: int = 0

    @property
    def job_id(self) -> str:
        return f"{self.model['short']}_{self.dataset}_{self.config_name}"


def split_item_budget(total: int, n: int) -> List[int]:
    """Split ``total`` questions evenly across ``n`` datasets (remainder to first buckets)."""
    if n <= 0:
        return []
    if total <= 0:
        return [0] * n
    base, rem = divmod(int(total), n)
    return [base + (1 if i < rem else 0) for i in range(n)]


def job_item_caps(
    datasets: List[Dict[str, str]],
    configs: List[Dict[str, Any]],
    max_items: int,
    *,
    per_dataset: bool,
    per_config: bool,
) -> Dict[Tuple[str, str], int]:
    """
    Compute question cap per (dataset, config) job.

    Default (per_config=False): ``max_items`` is split across all jobs for one model
    (e.g. 3 datasets × 2 configs = 6 jobs → 1000 total ≈ 167 each).

    per_config=True: ``max_items`` per NoRAG and per RAG, each split across datasets
    (≈ 334+333+333 per config → ~2000/model).

    per_dataset=True (with per_config): ``max_items`` on every dataset×config cell.
    """
    pairs: List[Tuple[str, str]] = []
    for ds in datasets:
        for cfg in configs:
            pairs.append((ds["name"], cfg["name"]))

    if not pairs:
        return {}

    if per_dataset and per_config:
        return {pair: int(max_items) for pair in pairs}

    if per_config:
        ds_names = [d["name"] for d in datasets]
        ds_shares = split_item_budget(max_items, len(ds_names))
        ds_cap = {name: cap for name, cap in zip(ds_names, ds_shares)}
        return {(ds, cfg): ds_cap[ds] for ds, cfg in pairs}

    shares = split_item_budget(max_items, len(pairs))
    return {pairs[i]: shares[i] for i in range(len(pairs))}


# Approximate HF hub download size (full safetensors, before 4-bit load).
MODEL_DOWNLOAD_GB: Dict[str, float] = {
    "microsoft/MediPhi-Instruct": 8.0,
    "google/medgemma-4b-it": 10.0,
    "google/medgemma-1.5-4b-it": 10.0,
    "dmis-lab/meerkat-7b-v1.0": 30.0,
    "dmis-lab/llama-3-meerkat-8b-v1.0": 32.0,
    "BioMistral/BioMistral-7B-DARE": 30.0,
    "internistai/base-7b-v0.2": 30.0,
    "aaditya/Llama3-OpenBioLLM-8B": 32.0,
    "HPAI-BSC/Qwen2.5-Aloe-Beta-7B": 30.0,
    "m42-health/Llama3.1-Med42-v2-8B": 32.0,
    "mistralai/Mistral-7B-Instruct-v0.3": 30.0,
    "meta-llama/Llama-3.1-8B-Instruct": 32.0,
    "meta-llama/Llama-3.2-3B-Instruct": 8.0,
    "Qwen/Qwen2.5-7B-Instruct": 30.0,
    "google/gemma-2-9b-it": 38.0,
}


def estimate_model_download_gb(model_id: str) -> float:
    if model_id in MODEL_DOWNLOAD_GB:
        return MODEL_DOWNLOAD_GB[model_id]
    low = model_id.lower()
    if "9b" in low or "gemma-2-9" in low:
        return 38.0
    if "8b" in low or "7b" in low:
        return 30.0
    if "4b" in low or "3b" in low or "phi" in low:
        return 10.0
    return 30.0


def is_disk_full_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "no space left on device" in msg or "os error 28" in msg


def hf_cache_home() -> Path:
    raw = os.environ.get("HF_HOME", "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return (Path.home() / ".cache" / "huggingface").resolve()


def hf_hub_cache_dir() -> Path:
    raw = os.environ.get("HUGGINGFACE_HUB_CACHE", "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return hf_cache_home() / "hub"


def hf_repo_cache_dir(model_id: str) -> Path:
    return hf_hub_cache_dir() / ("models--" + model_id.replace("/", "--"))


def disk_check_path() -> str:
    """Filesystem path used for free-space checks (HF cache mount)."""
    for candidate in (hf_cache_home(), Path("/workspace"), Path("/")):
        try:
            if candidate.exists():
                return str(candidate)
        except OSError:
            continue
    return "/"


def configure_hf_cache(explicit_dir: Optional[str] = None) -> str:
    """
    Pin HF hub cache. Auto-picks ``/workspace/hf_cache`` when /workspace has more
    free space than ``/`` (common on Vast.ai).
    """
    if explicit_dir:
        root = Path(explicit_dir).expanduser().resolve()
    else:
        default_root = Path.home() / ".cache" / "huggingface"
        workspace_root = Path("/workspace/hf_cache")
        root = default_root
        try:
            if Path("/workspace").is_dir():
                ws_free = shutil.disk_usage("/workspace").free
                root_free = shutil.disk_usage("/").free
                if ws_free > root_free + (2 * 1024**3):
                    root = workspace_root
                    LOGGER.info(
                        "HF cache: using /workspace/hf_cache (%.1f GB free vs %.1f GB on /)",
                        ws_free / (1024**3),
                        root_free / (1024**3),
                    )
        except OSError:
            pass

    root.mkdir(parents=True, exist_ok=True)
    hub = root / "hub"
    hub.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(root)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hub)
    os.environ["TRANSFORMERS_CACHE"] = str(hub)
    LOGGER.info("HF cache root: %s (hub: %s)", root, hub)
    return str(root)


def log_hf_cache_breakdown() -> None:
    hub = hf_hub_cache_dir()
    if not hub.is_dir():
        return
    rows: List[Tuple[float, str]] = []
    try:
        for child in hub.iterdir():
            if not child.is_dir() or not child.name.startswith("models--"):
                continue
            try:
                sz = sum(f.stat().st_size for f in child.rglob("*") if f.is_file())
            except OSError:
                sz = 0
            rows.append((sz / (1024**3), child.name))
    except OSError as exc:
        LOGGER.warning("HF cache breakdown failed: %s", exc)
        return
    if not rows:
        LOGGER.info("HF hub cache: empty under %s", hub)
        return
    rows.sort(reverse=True)
    LOGGER.info("HF hub cache under %s:", hub)
    for gb, name in rows[:12]:
        LOGGER.info("  %.1f GB  %s", gb, name)


def cleanup_hf_partial_downloads() -> float:
    """Delete incomplete HF downloads and orphan temp files. Returns ~GB freed."""
    freed_bytes = 0
    hub = hf_hub_cache_dir()
    if hub.is_dir():
        for path in list(hub.rglob("*.incomplete")):
            try:
                freed_bytes += path.stat().st_size
                path.unlink(missing_ok=True)
            except OSError:
                pass
        for path in list(hub.rglob("*.lock")):
            try:
                if path.name.endswith(".lock") and "refs" not in path.parts:
                    path.unlink(missing_ok=True)
            except OSError:
                pass
    hf_home = hf_cache_home()
    for pattern in ("**/*.partial", "**/download/*.tmp"):
        if not hf_home.is_dir():
            break
        for path in hf_home.glob(pattern):
            try:
                freed_bytes += path.stat().st_size
                path.unlink(missing_ok=True)
            except OSError:
                pass
    freed_gb = freed_bytes / (1024**3)
    if freed_gb > 0.01:
        LOGGER.info("Cleaned HF partial/temp files: ~%.2f GB", freed_gb)
    return freed_gb


def remove_hf_repo_cache_dir(model_id: str) -> float:
    """Remove models--ORG--NAME folder (handles failed/partial downloads scan_cache misses)."""
    repo = hf_repo_cache_dir(model_id)
    if not repo.is_dir():
        return 0.0
    try:
        before = disk_free_gb(disk_check_path())
        shutil.rmtree(repo)
        after = disk_free_gb(disk_check_path())
        freed = max(0.0, after - before)
        LOGGER.info("Removed HF repo dir %s (~%.1f GB freed)", repo.name, freed)
        return freed
    except OSError as exc:
        LOGGER.warning("Failed to remove HF repo dir %s: %s", repo, exc)
        return 0.0


def repo_cache_has_incomplete_download(model_id: str) -> bool:
    repo = hf_repo_cache_dir(model_id)
    if not repo.is_dir():
        return False
    try:
        return any(repo.rglob("*.incomplete"))
    except OSError:
        return False


def prepare_disk_for_model_load(
    model_id: str,
    *,
    min_disk_gb: float,
    prune_hf_cache: bool,
    jobs_by_model: Dict[str, List["JobSpec"]],
    force: bool,
) -> None:
    cleanup_hf_partial_downloads()
    if prune_hf_cache:
        prune_completed_model_caches(jobs_by_model, force=force, except_model_id=model_id)

    need_gb = max(float(min_disk_gb), estimate_model_download_gb(model_id))
    check = disk_check_path()

    if repo_cache_has_incomplete_download(model_id):
        LOGGER.warning(
            "Incomplete HF download detected for %s — removing partial cache before retry",
            model_id,
        )
        remove_hf_repo_cache_dir(model_id)
    elif hf_repo_cache_dir(model_id).is_dir() and disk_free_gb(check) < need_gb:
        LOGGER.warning(
            "Low disk (%.1f GB free, need %.1f) with existing cache for %s — removing stale repo dir",
            disk_free_gb(check),
            need_gb,
            model_id,
        )
        remove_hf_repo_cache_dir(model_id)

    log_disk_usage("before_load", check)
    log_hf_cache_breakdown()
    require_min_disk(need_gb, check)


def disk_free_gb(path: str = "/") -> float:
    try:
        return shutil.disk_usage(path).free / (1024**3)
    except OSError:
        return -1.0


def log_disk_usage(label: str, path: str = "/") -> None:
    try:
        u = shutil.disk_usage(path)
        LOGGER.info(
            "Disk [%s] %s: free=%.1f GB / total=%.1f GB (%.0f%% used)",
            label,
            path,
            u.free / (1024**3),
            u.total / (1024**3),
            100.0 * u.used / u.total if u.total else 0.0,
        )
    except OSError as exc:
        LOGGER.warning("Disk check failed for %s: %s", path, exc)


def require_min_disk(min_gb: float, path: str = "/") -> None:
    free = disk_free_gb(path)
    if free >= 0 and free < min_gb:
        hub = hf_hub_cache_dir()
        raise RuntimeError(
            f"Only {free:.1f} GB free on {path}; need at least {min_gb:.1f} GB to download the "
            f"next model weights (4-bit still downloads full safetensors to {hub}).\n"
            "Free space:\n"
            f"  rm -rf {hub}/models--microsoft--MediPhi-Instruct   # if MediPhi done\n"
            f"  rm -rf {hf_repo_cache_dir('dmis-lab/meerkat-7b-v1.0')}   # failed partial\n"
            "  pip cache purge && find ~/.cache/huggingface -name '*.incomplete' -delete\n"
            "Or: --hf_cache_dir /workspace/hf_cache  (if /workspace is larger)\n"
            "Or: rent a Vast instance with >=80 GB disk; run 7B models in batches with --prune_hf_cache."
        )


def prune_hf_model_cache(model_id: str) -> float:
    """Remove one model from the HF hub cache. Returns approximate GB freed."""
    try:
        from huggingface_hub import scan_cache_dir
    except ImportError:
        LOGGER.warning("huggingface_hub missing; skip HF cache prune for %s", model_id)
        return 0.0

    try:
        cache_info = scan_cache_dir()
    except Exception as exc:
        LOGGER.warning("HF cache scan failed: %s", exc)
        return 0.0

    hashes: List[str] = []
    for repo in cache_info.repos:
        if repo.repo_id == model_id:
            hashes.extend(rev.commit_hash for rev in repo.revisions)
    if not hashes:
        LOGGER.info("HF cache: nothing to prune for %s", model_id)
        return 0.0

    try:
        before = disk_free_gb(disk_check_path())
        strategy = cache_info.delete_revisions(*hashes)
        strategy.execute()
        after = disk_free_gb(disk_check_path())
        freed = max(0.0, after - before)
        LOGGER.info(
            "HF cache pruned for %s: ~%.1f GB freed (%d revision(s))",
            model_id,
            freed,
            len(hashes),
        )
        if freed < 0.5:
            remove_hf_repo_cache_dir(model_id)
        return freed
    except Exception as exc:
        LOGGER.warning("HF cache prune failed for %s: %s — trying rmtree", model_id, exc)
        return remove_hf_repo_cache_dir(model_id)


def model_all_jobs_done(model_jobs: List["JobSpec"], *, force: bool) -> bool:
    if force:
        return False
    for job in model_jobs:
        if not Path(f"{job.output_prefix}_predictions.csv").is_file():
            return False
    return True


def prune_completed_model_caches(
    jobs_by_model: Dict[str, List["JobSpec"]],
    *,
    force: bool,
    except_model_id: Optional[str] = None,
) -> None:
    """Drop HF hub cache for models whose CSVs are all present (safe on resume)."""
    for mid, mjobs in jobs_by_model.items():
        if except_model_id and mid == except_model_id:
            continue
        if model_all_jobs_done(mjobs, force=force):
            prune_hf_model_cache(mid)


# ---------------------------------------------------------------------------
# NVML energy metering
# ---------------------------------------------------------------------------
class NvmlEnergyMeter:
    """
    Per-query GPU energy via NVML Total Energy Consumption.

    API note (pynvml): ``nvmlDeviceGetTotalEnergyConsumption`` returns cumulative
    energy in **millijoules** since driver load (resets on power cycle / driver reload).
    Delta between start/stop is converted to joules (÷1000) for CSV columns.
    Falls back to mean power × elapsed when the counter is unsupported or wraps.
    """

    def __init__(self, device_index: int = 0) -> None:
        import pynvml

        pynvml.nvmlInit()
        self._pynvml = pynvml
        self.device_index = device_index
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        raw_name = pynvml.nvmlDeviceGetName(self.handle)
        self.gpu_name = raw_name.decode("utf-8") if isinstance(raw_name, bytes) else str(raw_name)
        self._supports_total_energy = self._probe_total_energy()
        self._e0_mj: Optional[int] = None
        self._t0: float = 0.0
        self._power_samples: List[float] = []
        if self._supports_total_energy:
            baseline = self._read_energy_mj()
            LOGGER.info(
                "NVML energy counter: supported | baseline=%s mJ | GPU=%s",
                baseline,
                self.gpu_name,
            )
        else:
            LOGGER.warning(
                "NVML GetTotalEnergyConsumption not supported on %s; using power×time fallback.",
                self.gpu_name,
            )

    def _probe_total_energy(self) -> bool:
        try:
            self._pynvml.nvmlDeviceGetTotalEnergyConsumption(self.handle)
            return True
        except self._pynvml.NVMLError:
            return False

    def _sync_cuda(self) -> None:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except Exception:
            pass

    def _read_energy_mj(self) -> Optional[int]:
        """Cumulative GPU energy in millijoules (NVML API)."""
        if not self._supports_total_energy:
            return None
        try:
            return int(self._pynvml.nvmlDeviceGetTotalEnergyConsumption(self.handle))
        except self._pynvml.NVMLError:
            return None

    def _read_power_w(self) -> Optional[float]:
        try:
            mw = self._pynvml.nvmlDeviceGetPowerUsage(self.handle)
            return float(mw) / 1000.0
        except self._pynvml.NVMLError:
            return None

    def read_baseline_mj(self) -> Optional[int]:
        """Current cumulative energy counter (for logging after reset)."""
        return self._read_energy_mj()

    def start(self) -> None:
        self._sync_cuda()
        self._e0_mj = self._read_energy_mj()
        self._t0 = time.perf_counter()
        self._power_samples = []
        pw = self._read_power_w()
        if pw is not None:
            self._power_samples.append(pw)

    def stop(self) -> Dict[str, Any]:
        self._sync_cuda()
        pw = self._read_power_w()
        if pw is not None:
            self._power_samples.append(pw)
        elapsed = max(time.perf_counter() - self._t0, 1e-9)

        energy_j: Optional[float] = None
        counter_wrap = False
        if self._supports_total_energy and self._e0_mj is not None:
            e1 = self._read_energy_mj()
            if e1 is not None:
                if e1 >= self._e0_mj:
                    delta_mj = e1 - self._e0_mj
                    energy_j = delta_mj / 1000.0
                else:
                    counter_wrap = True
                    LOGGER.debug(
                        "NVML energy counter decreased (%s -> %s mJ); counter may have reset.",
                        self._e0_mj,
                        e1,
                    )
        if energy_j is None and self._power_samples:
            mean_w = sum(self._power_samples) / len(self._power_samples)
            energy_j = mean_w * elapsed
        elif energy_j is None:
            energy_j = 0.0

        kwh = energy_j / 3_600_000.0
        out: Dict[str, Any] = {
            "energy_joules_nvml": round(energy_j, 6),
            "gpu_energy_kwh_nvml": round(kwh, 12),
            "gpu_name": self.gpu_name,
            "nvml_energy_counter_wrap": counter_wrap,
        }
        if self._power_samples:
            out["gpu_power_watts_mean_nvml"] = round(
                sum(self._power_samples) / len(self._power_samples), 2
            )
        return out

    def shutdown(self) -> None:
        try:
            self._pynvml.nvmlShutdown()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Reproducibility & environment
# ---------------------------------------------------------------------------
def set_global_seeds(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def reset_gpu_energy_counters(device_index: int = 0) -> bool:
    """
    Reset NVML cumulative energy counter via nvidia-smi.

    Recommended at the start of each model block on Vast.ai when per-query
    deltas look inconsistent (counter carries over from prior workloads).
    """
    import subprocess

    for cmd in (
        ["nvidia-smi", "-i", str(device_index), "-e", "0"],
        ["nvidia-smi", "-e", "0"],
    ):
        try:
            result = subprocess.run(
                cmd,
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if result.returncode == 0:
                LOGGER.info("Reset GPU energy counter: %s", " ".join(cmd))
                return True
            LOGGER.debug(
                "Energy reset attempt failed (%s): %s",
                " ".join(cmd),
                (result.stderr or result.stdout or "").strip(),
            )
        except FileNotFoundError:
            LOGGER.warning("nvidia-smi not found; cannot reset energy counters.")
            return False
        except subprocess.TimeoutExpired:
            LOGGER.warning("nvidia-smi energy reset timed out for %s", cmd)
    LOGGER.warning(
        "Could not reset GPU energy counters (non-fatal). "
        "Per-query NVML deltas may include prior workload if counter was not reset."
    )
    return False


def get_hf_token() -> str:
    return (
        os.environ.get("HF_TOKEN", "").strip()
        or os.environ.get("HUGGING_FACE_HUB_TOKEN", "").strip()
    )


def model_requires_hf_gate(model_id: str) -> bool:
    low = model_id.lower()
    return any(marker in low for marker in GATED_MODEL_MARKERS)


def require_hf_token_for_models(models: List[Dict[str, str]], *, strict: bool = True) -> None:
    """Fail fast if gated checkpoints are in the run list but HF_TOKEN is missing."""
    gated = [m for m in models if model_requires_hf_gate(m["id"])]
    token = get_hf_token()
    if gated and not token:
        ids = ", ".join(m["id"] for m in gated)
        raise ValueError(
            "HF_TOKEN (or HUGGING_FACE_HUB_TOKEN) is not set but required for gated models: "
            f"{ids}. Export your token before launching, e.g. export HF_TOKEN=hf_..."
        )
    if not strict or not token:
        return
    try:
        from huggingface_hub import HfApi

        who = HfApi(token=token).whoami()
        LOGGER.info("HF hub auth OK (user=%s)", who.get("name", who.get("email", "?")))
    except Exception as exc:
        raise ValueError(
            f"HF_TOKEN is set but Hugging Face authentication failed: {exc}"
        ) from exc


def verify_hf_model_access(models: List[Dict[str, str]]) -> None:
    """Warn when gated models (e.g. MedGemma) may lack Hub approval."""
    token = get_hf_token()
    if not token:
        return
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        for m in models:
            mid = m["id"]
            if not model_requires_hf_gate(mid):
                continue
            try:
                api.model_info(mid, token=token)
                LOGGER.info("HF access OK for %s", mid)
            except Exception as exc:
                err = str(exc).lower()
                if "401" in err or "403" in err or "gated" in err or "authorized" in err:
                    LOGGER.error(
                        "HF access NOT granted for %s (%s). "
                        "Skip with --exclude_models %s or replace for first batch.",
                        mid,
                        exc,
                        m["short"],
                    )
                else:
                    LOGGER.warning("Could not verify HF access for %s: %s", mid, exc)
    except ImportError:
        LOGGER.debug("huggingface_hub not available for model access preflight.")


def verify_l4_gpu(*, meter: Optional[NvmlEnergyMeter] = None, strict: bool = True) -> str:
    """Validate CUDA + NVML report an NVIDIA L4 (strict by default)."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available. This script requires a GPU instance.")

    torch_name = torch.cuda.get_device_name(0)
    nvml_name = meter.gpu_name if meter is not None else ""
    gpu_name = nvml_name or torch_name

    if strict and "l4" not in gpu_name.lower() and "l4" not in torch_name.lower():
        raise AssertionError(
            f"Expected NVIDIA L4 GPU, got NVML={nvml_name!r} torch={torch_name!r}. "
            "Use --allow_non_l4 only for local debugging."
        )

    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024**3)
    LOGGER.info(
        "GPU verified: %s | torch=%s | VRAM: %.1f GB | CC %d.%d",
        gpu_name,
        torch_name,
        vram_gb,
        props.major,
        props.minor,
    )
    return gpu_name


def _env_truthy(name: str, *, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def resolve_use_unsloth(cli_no_unsloth: bool) -> bool:
    """USE_UNSLOTH=1 (default) tries Unsloth first; --no_unsloth or USE_UNSLOTH=0 disables."""
    if cli_no_unsloth:
        return False
    return _env_truthy("USE_UNSLOTH", default=True)


def check_unsloth_available() -> Dict[str, Any]:
    """Import probe for startup diagnostics."""
    info: Dict[str, Any] = {"available": False, "version": None, "fast_lm": False, "error": None}
    try:
        import unsloth  # noqa: F401

        info["available"] = True
        info["version"] = getattr(unsloth, "__version__", "unknown")
        from unsloth import FastLanguageModel  # noqa: F401

        info["fast_lm"] = True
    except Exception as exc:
        info["error"] = str(exc)
    return info


def verify_unsloth_at_startup(*, use_unsloth: bool, require: bool) -> Dict[str, Any]:
    info = check_unsloth_available()
    if use_unsloth and info["available"] and info["fast_lm"]:
        LOGGER.info(
            "Unsloth OK (version=%s) — quantization backend: unsloth_4bit (FastLanguageModel).",
            info["version"],
        )
    elif use_unsloth:
        msg = (
            f"Unsloth not available ({info.get('error') or 'import failed'}). "
            "Install: pip install -U unsloth xformers accelerate"
        )
        if require:
            raise RuntimeError(msg)
        LOGGER.warning("%s Will fall back to bitsandbytes per model load.", msg)
    else:
        LOGGER.info("Unsloth disabled (--no_unsloth or USE_UNSLOTH=0); using bitsandbytes.")
    return info


def install_unsloth_deps() -> bool:
    """Install Unsloth + xformers (recommended on L4)."""
    import subprocess

    cmd = [sys.executable, "-m", "pip", "install", "-U", "unsloth", "xformers", "accelerate"]
    LOGGER.info("Installing Unsloth stack: %s", " ".join(cmd))
    try:
        subprocess.check_call(cmd)
    except Exception as exc:
        LOGGER.error("Unsloth install failed: %s", exc)
        return False
    ok = check_unsloth_available()
    if ok["available"]:
        LOGGER.info("Unsloth install OK (version=%s).", ok.get("version"))
        return True
    LOGGER.error("Unsloth still not importable after pip install: %s", ok.get("error"))
    return False


def install_deps_if_requested(do_install: bool, install_unsloth: bool = False) -> None:
    if not do_install and not install_unsloth:
        return
    import subprocess

    if do_install:
        cmd = [sys.executable, "-m", "pip", "install", "-U", *VAST_L4_DEPS]
        LOGGER.info("Installing dependencies: %s", " ".join(cmd))
        subprocess.check_call(cmd)
    if do_install or install_unsloth:
        install_unsloth_deps()


def slugify_model_id(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_id.replace("/", "__"))


def verify_rag_corpus(rag_index_dir: Path, *, corpus: str = "paper_556") -> None:
    """Fail fast if requested RAG corpus files are missing."""
    from eval_benchmarks import (
        _paper_rag_file_pair,
        _paper_t1_rag_file_pair,
        _repo_kaggle_working_rag_index,
    )

    profile = (corpus or os.environ.get("GP_CORPUS") or "paper_556").strip().lower()
    if profile in ("t1", "paper-t1"):
        profile = "paper_t1"

    roots = [rag_index_dir]
    repo = _repo_kaggle_working_rag_index()
    if repo:
        roots.append(Path(repo))
    for root in roots:
        if profile == "paper_t1":
            pair = _paper_t1_rag_file_pair(str(root))
            if pair:
                LOGGER.info("RAG T1 corpus found under %s", root)
                return
            # Promoted primary (chunks.jsonl == T1) also OK
            if (root / "chunks.jsonl").is_file() and (root / "index.faiss").is_file():
                LOGGER.info("RAG primary index.faiss found under %s (treat as T1 when GP_CORPUS=paper_t1)", root)
                return
        else:
            pair = _paper_rag_file_pair(str(root))
            if pair:
                LOGGER.info("RAG paper-556 corpus found under %s", root)
                return
            if (root / "chunks.jsonl").is_file() and (root / "index.faiss").is_file():
                LOGGER.info("RAG primary corpus found under %s", root)
                return
    raise FileNotFoundError(
        f"RAG corpus missing (wanted {profile}). Expected T1 sidecars "
        f"(chunks_paper_t1.jsonl + index_paper_t1.faiss) or paper-556 / primary under "
        f"{rag_index_dir} or kaggle_working/rag_index/"
    )


def pin_rag_corpus(rag_index_dir: Path, *, corpus: str = "paper_556") -> None:
    """Pin env to paper_556, paper_t1, or primary index.faiss/chunks.jsonl."""
    from eval_benchmarks import (
        _paper_rag_file_pair,
        _paper_t1_rag_file_pair,
        _pin_rag_files,
        _repo_kaggle_working_rag_index,
    )

    profile = (corpus or os.environ.get("GP_CORPUS") or "paper_556").strip().lower()
    if profile in ("t1", "paper-t1"):
        profile = "paper_t1"

    roots: List[str] = []
    if rag_index_dir.is_dir():
        roots.append(str(rag_index_dir.resolve()))
    repo_rag = _repo_kaggle_working_rag_index()
    if repo_rag:
        roots.append(repo_rag)
    seen: set[str] = set()
    for d in roots:
        ad = os.path.abspath(d)
        if ad in seen:
            continue
        seen.add(ad)
        if profile == "paper_t1":
            pair = _paper_t1_rag_file_pair(ad)
            if pair:
                ip, cp = pair
                _pin_rag_files(ad, ip, cp)
                os.environ["GP_CORPUS"] = "paper_t1"
                os.environ.pop("GP_RAG_PAPER_556", None)
                os.environ["RAG_TOP_K"] = "3"
                LOGGER.info("RAG T1 corpus pinned:\n  chunks: %s\n  index:  %s", cp, ip)
                return
            # Fall back to promoted primary if sidecars absent
            ip = os.path.join(ad, "index.faiss")
            cp = os.path.join(ad, "chunks.jsonl")
            if os.path.isfile(ip) and os.path.isfile(cp):
                _pin_rag_files(ad, ip, cp)
                os.environ["GP_CORPUS"] = "paper_t1"
                os.environ.pop("GP_RAG_PAPER_556", None)
                os.environ["RAG_TOP_K"] = "3"
                LOGGER.info("RAG primary (T1-promoted) pinned:\n  chunks: %s\n  index:  %s", cp, ip)
                return
        else:
            pair = _paper_rag_file_pair(ad)
            if pair:
                ip, cp = pair
                _pin_rag_files(ad, ip, cp)
                os.environ["GP_RAG_PAPER_556"] = "1"
                os.environ["GP_CORPUS"] = "paper_556"
                os.environ["RAG_TOP_K"] = "3"
                LOGGER.info("RAG paper-556 pinned:\n  chunks: %s\n  index:  %s", cp, ip)
                return
    raise FileNotFoundError(
        f"RAG corpus not found for profile={profile!r}. Place matching chunks/index under "
        f"{rag_index_dir} or kaggle_working/rag_index/"
    )


def pin_paper_rag_corpus(rag_index_dir: Path) -> None:
    """Back-compat: pin paper-556 (or GP_CORPUS if set)."""
    corpus = (os.environ.get("GP_CORPUS") or "paper_556").strip().lower()
    pin_rag_corpus(rag_index_dir, corpus=corpus)


def clear_rag_pins() -> None:
    for key in (
        "RAG_INDEX_DIR",
        "RAG_FAISS_INDEX",
        "RAG_CHUNKS_JSONL",
        "GP_RAG_PAPER_556",
        "GP_CORPUS",
    ):
        os.environ.pop(key, None)


# ---------------------------------------------------------------------------
# Model loading (Unsloth → bitsandbytes fallback)
# ---------------------------------------------------------------------------
def load_model_for_benchmark(
    model_id: str,
    *,
    use_unsloth: bool = True,
    use_4bit: bool = True,
    require_unsloth: bool = False,
) -> Tuple[Any, Any, str]:
    """
    Load one model for inference. Returns (model, tokenizer, backend_label).
    Tries Unsloth FastLanguageModel first when USE_UNSLOTH=1 (default).
    """
    os.environ["GP_MODEL_SLM"] = model_id
    os.environ["GP_MODEL_LLM"] = model_id
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    if use_unsloth:
        try:
            from unsloth import FastLanguageModel

            LOGGER.info("Using Unsloth 4-bit loading for %s ...", model_id)
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=model_id,
                max_seq_length=2048,
                dtype=None,
                load_in_4bit=use_4bit,
                token=hf_token,
            )
            FastLanguageModel.for_inference(model)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            backend = "unsloth_4bit" if use_4bit else "unsloth_fp16"
            LOGGER.info("Quantization backend: %s | model=%s", backend, model_id)
            return model, tokenizer, backend
        except Exception as exc:
            msg = f"Unsloth load failed for {model_id}: {exc}"
            if require_unsloth or is_disk_full_error(exc):
                hint = (
                    f" Need ~{estimate_model_download_gb(model_id):.0f} GB free on {disk_check_path()}."
                    if is_disk_full_error(exc)
                    else ""
                )
                raise RuntimeError(msg + hint) from exc
            LOGGER.warning("%s — falling back to bitsandbytes.", msg)

    from real_model_runner import load_one_model

    LOGGER.info("Quantization backend: bitsandbytes | loading %s via real_model_runner ...", model_id)
    model, tokenizer = load_one_model("slm", use_4bit=use_4bit)
    backend = "bitsandbytes_4bit" if use_4bit else "fp16"
    LOGGER.info("Quantization backend: %s | model=%s", backend, model_id)
    return model, tokenizer, backend


def unload_model(model: Any) -> None:
    del model
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def prewarm_rag_index() -> None:
    from real_model_runner import ensure_rag_index_env, prewarm_faiss_index, print_startup_diagnostics

    ensure_rag_index_env()
    print_startup_diagnostics()
    if not prewarm_faiss_index():
        LOGGER.warning("FAISS prewarm failed — check faiss-cpu and RAG paths.")


# ---------------------------------------------------------------------------
# Job execution
# ---------------------------------------------------------------------------
def build_jobs(
    models: List[Dict[str, str]],
    datasets: List[Dict[str, str]],
    configs: List[Dict[str, Any]],
    output_dir: Path,
    max_items_by_job: Dict[Tuple[str, str], int],
) -> List[JobSpec]:
    jobs: List[JobSpec] = []
    for model in models:
        for ds in datasets:
            for cfg in configs:
                prefix = output_dir / f"{model['short']}_{ds['name']}_{cfg['name']}"
                cap = int(max_items_by_job.get((ds["name"], cfg["name"]), 0))
                jobs.append(
                    JobSpec(
                        model=model,
                        dataset=ds["name"],
                        dataset_label=ds["label"],
                        config_name=cfg["name"],
                        use_rag=bool(cfg["use_rag"]),
                        output_prefix=str(prefix),
                        max_items=cap,
                    )
                )
    return jobs


def make_run_fn(
    models_dict: Dict[str, Tuple[Any, Any]],
    meter: NvmlEnergyMeter,
    quantization_backend: str,
) -> Callable[[str, str, bool], Dict[str, Any]]:
    from real_model_runner import run_single

    def run_fn(model_key: str, question: str, use_rag: bool) -> Dict[str, Any]:
        meter.start()
        out = run_single(question, model_key=model_key, use_rag=use_rag, models_dict=models_dict)
        telem = meter.stop()
        if out.get("latency_seconds") in (None, ""):
            out["latency_seconds"] = out.get("latency")
        out.update(telem)
        out["quantization_backend"] = quantization_backend
        return out

    return run_fn


def run_single_job(
    job: JobSpec,
    *,
    seed: int,
    rag_index_dir: Path,
    meter: NvmlEnergyMeter,
    models_dict: Dict[str, Tuple[Any, Any]],
    quantization_backend: str,
) -> Dict[str, Any]:
    from eval_benchmarks import (
        PUBMEDQA_LABELED_SPLIT,
        _evaluate_free_text_for_model,
        _evaluate_mcq_for_model,
        _load_items,
        _model_ids_snapshot,
        _set_bootstrap_rng,
        _write_prediction_artifacts,
    )

    t_job = time.perf_counter()
    LOGGER.info("=" * 72)
    LOGGER.info(
        "JOB %s | model=%s | dataset=%s | config=%s",
        job.job_id,
        job.model["id"],
        job.dataset,
        job.config_name,
    )

    if job.use_rag:
        pin_paper_rag_corpus(rag_index_dir)

    _set_bootstrap_rng(seed)
    cap = int(job.max_items)
    items = _load_items(job.dataset, "", cap, seed)
    LOGGER.info(
        "Loaded n=%d items (cap=%d for %s, seed=%d)",
        len(items),
        cap,
        job.dataset,
        seed,
    )

    os.environ["GP_MODEL_SLM"] = job.model["id"]
    model_ids = {
        "slm_model_id": job.model["id"],
        "llm_model_id": job.model["id"],
    }

    cfg_tuple = (f"{job.model['short']}_{job.config_name}", "slm", job.use_rag)
    run_fn = make_run_fn(models_dict, meter, quantization_backend)

    if job.dataset in MCQ_BENCHMARKS:
        metrics, rows = _evaluate_mcq_for_model(
            items,
            run_fn,
            job.dataset,
            "slm",
            model_ids=model_ids,
            active_configs=[cfg_tuple],
        )
    else:
        metrics, rows = _evaluate_free_text_for_model(
            items,
            run_fn,
            job.dataset,
            "slm",
            model_ids=model_ids,
            active_configs=[cfg_tuple],
        )

    cfg_key = cfg_tuple[0]
    run_metrics = metrics.get(cfg_key, {})
    acc_mean = run_metrics.get("mean")
    if acc_mean is None:
        acc_mean = run_metrics.get("pubmedqa_label_accuracy_mean")
    meta = {
        "job_id": job.job_id,
        "model_id": job.model["id"],
        "model_family": job.model["family"],
        "dataset": job.dataset,
        "dataset_label": job.dataset_label,
        "config": job.config_name,
        "use_rag": job.use_rag,
        "max_items": cap,
        "subset_seed": seed,
        "n_items": len(items),
        "quantization_backend": quantization_backend,
        "gpu_name": meter.gpu_name,
        "rag_top_k": int(os.environ.get("RAG_TOP_K", "3")),
        "rag_faiss_index": os.environ.get("RAG_FAISS_INDEX", ""),
        "rag_chunks_jsonl": os.environ.get("RAG_CHUNKS_JSONL", ""),
        "pubmedqa_split": PUBMEDQA_LABELED_SPLIT if job.dataset == "pubmedqa" else "",
        "metrics": run_metrics,
        "wall_seconds": round(time.perf_counter() - t_job, 2),
    }
    _write_prediction_artifacts(job.output_prefix, rows, meta)

    # Summary stats for this job
    latencies = [float(r["latency_seconds"]) for r in rows if r.get("latency_seconds") not in (None, "")]
    energies = [float(r["energy_joules_nvml"]) for r in rows if r.get("energy_joules_nvml") not in (None, "")]
    correct = [r for r in rows if r.get("label_correct") in (True, 1, 1.0)]
    summary = {
        "job_id": job.job_id,
        "n_rows": len(rows),
        "accuracy": acc_mean,
        "accuracy_ci": (
            run_metrics.get("ci_lower") or run_metrics.get("pubmedqa_label_accuracy_ci_lower"),
            run_metrics.get("ci_upper") or run_metrics.get("pubmedqa_label_accuracy_ci_upper"),
        ),
        "label_accuracy": run_metrics.get("pubmedqa_label_accuracy_mean"),
        "mean_latency_s": round(sum(latencies) / len(latencies), 4) if latencies else None,
        "total_energy_kwh_nvml": round(sum(energies) / 3_600_000.0, 8) if energies else None,
        "mean_energy_j_nvml": round(sum(energies) / len(energies), 6) if energies else None,
        "output_csv": f"{job.output_prefix}_predictions.csv",
        "wall_seconds": meta["wall_seconds"],
        "status": "ok",
    }
    return summary


def print_final_summary(summaries: List[Dict[str, Any]]) -> None:
    LOGGER.info("\n" + "=" * 72)
    LOGGER.info("BENCHMARK CAMPAIGN SUMMARY (%d jobs)", len(summaries))
    LOGGER.info("=" * 72)
    ok = [s for s in summaries if s.get("status") == "ok"]
    skipped = [s for s in summaries if s.get("status") == "skipped"]
    failed = [s for s in summaries if s.get("status") == "failed"]

    hdr = f"{'Job':<40} {'Acc':>7} {'Lat(s)':>8} {'E/query(J)':>12} {'N':>5}"
    LOGGER.info(hdr)
    LOGGER.info("-" * len(hdr))
    for s in ok:
        acc = s.get("accuracy")
        if acc is None:
            acc = s.get("label_accuracy")
        acc_s = f"{acc:.3f}" if isinstance(acc, (int, float)) and acc == acc else "n/a"
        lat = s.get("mean_latency_s")
        lat_s = f"{lat:.3f}" if lat is not None else "n/a"
        ej = s.get("mean_energy_j_nvml")
        ej_s = f"{ej:.4f}" if ej is not None else "n/a"
        LOGGER.info(
            "%-40s %7s %8s %12s %5d",
            s["job_id"][:40],
            acc_s,
            lat_s,
            ej_s,
            s.get("n_rows", 0),
        )

    LOGGER.info(
        "\nCompleted: %d | Skipped: %d | Failed: %d",
        len(ok),
        len(skipped),
        len(failed),
    )
    if failed:
        LOGGER.info("Failures:")
        for s in failed:
            LOGGER.info("  %s: %s", s["job_id"], s.get("error", "unknown"))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Vast.ai L4 benchmark campaign: 8 models × 2 configs × 3 datasets."
    )
    p.add_argument(
        "--output_dir",
        type=str,
        default=str(SCRIPT_DIR / "vast_l4_results"),
        help="Directory for per-job predictions CSV/JSON.",
    )
    p.add_argument("--seed", type=int, default=42, help="Fixed subset seed (reproducible draws).")
    p.add_argument(
        "--max_items",
        type=int,
        default=1000,
        help="Question budget. Default: split across all jobs for one model (NoRAG+RAG, all "
        "datasets → ~167×6≈1000 total). Use --max_items_per_config for ~1000 per config "
        "(~2000/model).",
    )
    p.add_argument(
        "--max_items_per_config",
        action="store_true",
        help="Apply --max_items separately to NoRAG and RAG (~334+333+333 per config → "
        "~2000/model with 3 datasets).",
    )
    p.add_argument(
        "--max_items_per_dataset",
        action="store_true",
        help="With --max_items_per_config: apply --max_items to EACH dataset×config cell "
        "(legacy: 1000×3×2=6000 per model).",
    )
    p.add_argument(
        "--rag_index_dir",
        type=str,
        default=str(SCRIPT_DIR / "kaggle_working" / "rag_index"),
        help="Folder with paper_t1 / paper_556 sidecars or primary index.faiss + chunks.jsonl.",
    )
    p.add_argument(
        "--rag_corpus",
        type=str,
        default="",
        choices=["", "paper_t1", "paper_556", "external"],
        help="Retrieval corpus profile (default: GP_CORPUS or paper_556). Use paper_t1 for ~5500-chunk T1.",
    )
    p.add_argument(
        "--model_set",
        type=str,
        default="paper8",
        choices=["paper8", "research15"],
        help="Model catalog: paper8 (legacy 8) or research15 (extended shortlist).",
    )
    p.add_argument(
        "--models",
        type=str,
        default="all",
        help="Comma-separated model short names (e.g. MediPhi,MedGemma4B) or 'all'.",
    )
    p.add_argument(
        "--datasets",
        type=str,
        default="all",
        help="Comma-separated: medqa,pubmedqa,mmlu_med,medmcqa or 'all' / 'n100'.",
    )
    p.add_argument(
        "--configs",
        type=str,
        default="all",
        help="NoRAG,RAG or 'all'.",
    )
    p.add_argument("--no_unsloth", action="store_true", help="Skip Unsloth; use bitsandbytes only (overrides USE_UNSLOTH=1).")
    p.add_argument(
        "--require_unsloth",
        action="store_true",
        help="Fail if Unsloth is missing or model load falls back to bitsandbytes.",
    )
    p.add_argument(
        "--check_unsloth",
        action="store_true",
        help="Print Unsloth import probe and exit (python -c alternative).",
    )
    p.add_argument(
        "--install_unsloth",
        action="store_true",
        help="pip install -U unsloth xformers accelerate before run.",
    )
    p.add_argument("--no_4bit", action="store_true", help="Disable 4-bit (may OOM on L4 for 7B+).")
    p.add_argument("--force", action="store_true", help="Re-run jobs even if output CSV exists.")
    p.add_argument("--install_deps", action="store_true", help="pip install required packages before run.")
    p.add_argument("--allow_non_l4", action="store_true", help="Skip L4 GPU assertion (debug only).")
    p.add_argument(
        "--skip_hf_token_check",
        action="store_true",
        help="Do not require HF_TOKEN (not recommended; gated models will fail at load).",
    )
    p.add_argument(
        "--exclude_models",
        type=str,
        default="",
        help="Comma-separated short names to skip (e.g. MedGemma4B if HF approval pending).",
    )
    p.add_argument(
        "--smoke_test",
        action="store_true",
        help="Preflight: --max_items 10 split across datasets (~3–4 each job), smoke_test output dir.",
    )
    p.add_argument(
        "--no_energy_reset",
        action="store_true",
        help="Skip nvidia-smi energy counter reset at each model load.",
    )
    p.add_argument(
        "--prune_hf_cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Delete each model from HF hub cache after its jobs finish (default: on).",
    )
    p.add_argument(
        "--min_disk_gb",
        type=float,
        default=0.0,
        help="Minimum GB free before each model load (0=use per-model estimate: ~8GB 4B, ~30GB 7B).",
    )
    p.add_argument(
        "--hf_cache_dir",
        type=str,
        default="",
        help="HF cache root (default: auto — /workspace/hf_cache if /workspace has more space than /).",
    )
    p.add_argument("--dry_run", action="store_true", help="Print job list and exit.")
    p.add_argument("--log_file", type=str, default="", help="Optional log file path.")
    # Jupyter/Kaggle/Colab inject ``-f kernel-….json`` into sys.argv; ignore it.
    args, unknown = p.parse_known_args()
    rest: List[str] = []
    i = 0
    while i < len(unknown):
        if unknown[i] == "-f" and i + 1 < len(unknown):
            i += 2
            continue
        if unknown[i].endswith(".json") and "kernel" in unknown[i].replace("\\", "/").lower():
            i += 1
            continue
        rest.append(unknown[i])
        i += 1
    if rest:
        LOGGER.warning("Ignoring unrecognized argv: %s", rest)
    return args


def _is_jupyter_kernel_launch(argv: Optional[List[str]] = None) -> bool:
    """True when this module is loaded via notebook paste (kernel -f …json only)."""
    av = list(argv if argv is not None else sys.argv)
    if len(av) >= 3 and av[1] == "-f" and str(av[2]).endswith(".json"):
        return True
    launcher = Path(str(av[0])).name.lower() if av else ""
    return "kernel_launcher" in launcher and any(a == "-f" for a in av[1:])


def _model_catalog(model_set: str) -> List[Dict[str, str]]:
    ms = (model_set or "paper8").strip().lower()
    if ms in ("research15", "15", "research"):
        return list(RESEARCH_15_MODELS)
    return list(ALL_MODELS)


def filter_models(spec: str, exclude: str = "", *, model_set: str = "paper8") -> List[Dict[str, str]]:
    catalog = _model_catalog(model_set)
    if spec.strip().lower() == "all":
        out = list(catalog)
    else:
        wanted = {x.strip() for x in spec.split(",") if x.strip()}
        out = [m for m in catalog if m["short"] in wanted or m["id"] in wanted]
        if len(out) != len(wanted):
            missing = wanted - {m["short"] for m in out} - {m["id"] for m in out}
            raise ValueError(f"Unknown model(s): {missing}. Catalog={model_set} ({len(catalog)} models).")
    if exclude.strip():
        excl = {x.strip() for x in exclude.split(",") if x.strip()}
        out = [m for m in out if m["short"] not in excl and m["id"] not in excl]
        if excl:
            LOGGER.info("Excluded models: %s", ", ".join(sorted(excl)))
    if not out:
        raise ValueError("No models left after --models / --exclude_models filters.")
    return out


def filter_datasets(spec: str) -> List[Dict[str, str]]:
    raw = spec.strip().lower()
    catalog = list(DATASETS_N100)  # superset of DATASETS
    if raw in ("all", ""):
        return list(DATASETS)
    if raw in ("n100", "pilot", "extended4"):
        return list(DATASETS_N100)
    wanted = {x.strip() for x in spec.split(",") if x.strip()}
    out = [d for d in catalog if d["name"] in wanted]
    if len(out) != len(wanted):
        raise ValueError(f"Unknown dataset(s): {wanted - {d['name'] for d in out}}")
    return out


def filter_configs(spec: str) -> List[Dict[str, Any]]:
    if spec.strip().lower() == "all":
        return list(CONFIGS)
    wanted = {x.strip() for x in spec.split(",") if x.strip()}
    out = [c for c in CONFIGS if c["name"] in wanted]
    if len(out) != len(wanted):
        raise ValueError(f"Unknown config(s): {wanted - {c['name'] for c in out}}")
    return out


def setup_logging(log_file: str) -> None:
    handlers: List[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
    )


def main() -> int:
    ensure_eval_benchmarks_on_path()
    args = parse_args()
    setup_logging(args.log_file)

    default_output = str(SCRIPT_DIR / "vast_l4_results")
    if args.smoke_test:
        args.max_items = 10
        if args.output_dir == default_output:
            args.output_dir = str(SCRIPT_DIR / "vast_l4_results" / "smoke_test")
        LOGGER.info("SMOKE TEST mode: max_items=10, output_dir=%s", args.output_dir)

    install_deps_if_requested(args.install_deps, install_unsloth=args.install_unsloth)
    set_global_seeds(args.seed)

    use_unsloth = resolve_use_unsloth(args.no_unsloth)

    if args.check_unsloth:
        info = check_unsloth_available()
        print(json.dumps(info, indent=2))
        if info["available"]:
            print("Unsloth OK — run benchmarks with USE_UNSLOTH=1 (default).")
            return 0
        print("Unsloth FAILED — run: pip install -U unsloth xformers accelerate")
        return 1

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    rag_index_dir = Path(args.rag_index_dir).resolve()
    configure_hf_cache(args.hf_cache_dir.strip() or None)

    models = filter_models(args.models, exclude=args.exclude_models, model_set=args.model_set)
    datasets = filter_datasets(args.datasets)
    configs = filter_configs(args.configs)
    corpus = (args.rag_corpus or os.environ.get("GP_CORPUS") or "paper_556").strip().lower()
    if corpus in ("t1", "paper-t1"):
        corpus = "paper_t1"
    os.environ["GP_CORPUS"] = corpus
    item_caps = job_item_caps(
        datasets,
        configs,
        args.max_items,
        per_dataset=args.max_items_per_dataset,
        per_config=args.max_items_per_config,
    )
    jobs = build_jobs(models, datasets, configs, output_dir, item_caps)
    per_model_total = sum(item_caps.values())
    if args.max_items_per_config and args.max_items_per_dataset:
        budget_mode = "per_dataset_per_config"
    elif args.max_items_per_config:
        budget_mode = "per_config"
    else:
        budget_mode = "split_total"

    if args.dry_run:
        verify_unsloth_at_startup(use_unsloth=use_unsloth, require=False)
        LOGGER.info(
            "DRY RUN | %d models × %d datasets × %d configs = %d jobs | seed=%d",
            len(models),
            len(datasets),
            len(configs),
            len(jobs),
            args.seed,
        )
        LOGGER.info(
            "Question budget (%s): %s -> %d per model",
            budget_mode,
            item_caps,
            per_model_total,
        )
        if not args.skip_hf_token_check:
            require_hf_token_for_models(models, strict=False)
        for j in jobs:
            LOGGER.info(
                "  [dry-run] %s (n=%d) -> %s_predictions.csv",
                j.job_id,
                j.max_items,
                j.output_prefix,
            )
        LOGGER.info(
            "MMLU-Med note: dev split may yield <1000 items; document actual n in paper methods."
        )
        return 0

    if not args.skip_hf_token_check:
        require_hf_token_for_models(models, strict=True)
        verify_hf_model_access(models)

    verify_rag_corpus(rag_index_dir, corpus=corpus)
    pin_rag_corpus(rag_index_dir, corpus=corpus)

    verify_unsloth_at_startup(use_unsloth=use_unsloth, require=args.require_unsloth)

    meter = NvmlEnergyMeter(device_index=0)
    verify_l4_gpu(meter=meter, strict=not args.allow_non_l4)

    LOGGER.info(
        "Campaign: %d models × %d datasets × %d configs = %d jobs",
        len(models),
        len(datasets),
        len(configs),
        len(jobs),
    )
    LOGGER.info("Output directory: %s", output_dir)
    LOGGER.info(
        "Seed=%d budget=%s caps=%s total_per_model=%d RAG_TOP_K=%s use_unsloth=%s corpus=%s model_set=%s",
        args.seed,
        budget_mode,
        item_caps,
        per_model_total,
        os.environ.get("RAG_TOP_K"),
        use_unsloth,
        corpus,
        args.model_set,
    )
    if args.max_items > 0:
        LOGGER.info(
            "Note: MMLU-Med dev may return fewer than its cap; actual n is logged per job."
        )

    summaries: List[Dict[str, Any]] = []
    manifest_path = output_dir / "campaign_manifest.jsonl"

    try:
        # Group jobs by model so each checkpoint loads once (6 jobs × ~167q ≈ 1000/model default).
        jobs_by_model: Dict[str, List[JobSpec]] = {}
        for job in jobs:
            jobs_by_model.setdefault(job.model["id"], []).append(job)

        job_index = 0
        if args.prune_hf_cache:
            log_disk_usage("campaign_start", disk_check_path())
            cleanup_hf_partial_downloads()
            prune_completed_model_caches(jobs_by_model, force=args.force)
            log_disk_usage("after_prune_completed", disk_check_path())
            log_hf_cache_breakdown()

        for model_id, model_jobs in jobs_by_model.items():
            LOGGER.info("=" * 72)
            LOGGER.info("Loading model once for %d jobs: %s", len(model_jobs), model_id)

            if not args.no_energy_reset:
                reset_gpu_energy_counters(meter.device_index)
                baseline_mj = meter.read_baseline_mj()
                if baseline_mj is not None:
                    LOGGER.info("NVML energy baseline after reset: %s mJ", baseline_mj)

            pending = []
            for job in model_jobs:
                job_index += 1
                csv_path = Path(f"{job.output_prefix}_predictions.csv")
                if csv_path.is_file() and not args.force:
                    LOGGER.info("[%d/%d] SKIP %s (exists)", job_index, len(jobs), job.job_id)
                    summaries.append(
                        {"job_id": job.job_id, "status": "skipped", "output_csv": str(csv_path)}
                    )
                else:
                    pending.append((job_index, job))

            if not pending:
                if args.prune_hf_cache and model_all_jobs_done(model_jobs, force=args.force):
                    prune_hf_model_cache(model_id)
                    log_disk_usage("after_prune_completed", disk_check_path())
                continue

            prepare_disk_for_model_load(
                model_id,
                min_disk_gb=args.min_disk_gb,
                prune_hf_cache=args.prune_hf_cache,
                jobs_by_model=jobs_by_model,
                force=args.force,
            )

            rag_jobs = [j for _, j in pending if j.use_rag]
            if rag_jobs:
                pin_paper_rag_corpus(rag_index_dir)
                prewarm_rag_index()
                LOGGER.info(
                    "RAG prewarmed once for %d RAG job(s) (embedder + reranker cached).",
                    len(rag_jobs),
                )

            model, tokenizer, q_backend = load_model_for_benchmark(
                model_id,
                use_unsloth=use_unsloth,
                use_4bit=not args.no_4bit,
                require_unsloth=args.require_unsloth,
            )
            models_dict = {"slm": (model, tokenizer)}

            try:
                for job_index, job in pending:
                    LOGGER.info("[%d/%d] START %s", job_index, len(jobs), job.job_id)
                    try:
                        summary = run_single_job(
                            job,
                            seed=args.seed,
                            rag_index_dir=rag_index_dir,
                            meter=meter,
                            models_dict=models_dict,
                            quantization_backend=q_backend,
                        )
                        summaries.append(summary)
                        with open(manifest_path, "a", encoding="utf-8") as mf:
                            mf.write(json.dumps(summary, ensure_ascii=False) + "\n")
                        LOGGER.info(
                            "[%d/%d] DONE %s | acc=%s | mean_lat=%ss",
                            job_index,
                            len(jobs),
                            job.job_id,
                            summary.get("accuracy") or summary.get("label_accuracy"),
                            summary.get("mean_latency_s"),
                        )
                    except Exception as exc:
                        LOGGER.error("[%d/%d] FAILED %s: %s", job_index, len(jobs), job.job_id, exc)
                        LOGGER.debug(traceback.format_exc())
                        fail = {
                            "job_id": job.job_id,
                            "status": "failed",
                            "error": str(exc),
                            "traceback": traceback.format_exc(),
                        }
                        summaries.append(fail)
                        with open(manifest_path, "a", encoding="utf-8") as mf:
                            mf.write(json.dumps(fail, ensure_ascii=False) + "\n")
            finally:
                unload_model(model)
                models_dict.clear()
                if args.prune_hf_cache:
                    prune_hf_model_cache(model_id)
                    log_disk_usage("after_prune", disk_check_path())
    finally:
        meter.shutdown()

    # Write aggregate summary JSON
    summary_path = output_dir / "campaign_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "seed": args.seed,
                "max_items": args.max_items,
                "max_items_per_config": args.max_items_per_config,
                "max_items_per_dataset": args.max_items_per_dataset,
                "item_caps": {f"{ds}_{cfg}": cap for (ds, cfg), cap in item_caps.items()},
                "per_model_total": per_model_total,
                "budget_mode": budget_mode,
                "use_unsloth": use_unsloth,
                "unsloth_probe": check_unsloth_available(),
                "n_jobs": len(jobs),
                "gpu": meter.gpu_name,
                "summaries": summaries,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    LOGGER.info("Wrote %s", summary_path)

    print_final_summary(summaries)
    n_failed = sum(1 for s in summaries if s.get("status") == "failed")
    return 1 if n_failed else 0


def _find_kaggle_rag_dir() -> Path:
    """Locate attached rag-index (prefer T1 sidecars)."""
    kin = Path("/kaggle/input")
    if kin.is_dir():
        for ip in kin.rglob("index_paper_t1.faiss"):
            if (ip.parent / "chunks_paper_t1.jsonl").is_file() and ip.stat().st_size > 64:
                return ip.parent.resolve()
        for ip in kin.rglob("index.faiss"):
            if (ip.parent / "chunks.jsonl").is_file() and ip.stat().st_size > 64:
                return ip.parent.resolve()
        for ip in kin.rglob("index_paper_556.faiss"):
            if (ip.parent / "chunks_paper_556.jsonl").is_file():
                return ip.parent.resolve()
    local = SCRIPT_DIR / "kaggle_working" / "rag_index"
    if (local / "index_paper_t1.faiss").is_file() or (local / "index.faiss").is_file():
        return local.resolve()
    raise FileNotFoundError(
        "Attach Kaggle dataset with T1 RAG files "
        "(chunks_paper_t1.jsonl + index_paper_t1.faiss, or chunks.jsonl + index.faiss)."
    )


def kaggle_go(
    models: str = "MediPhi",
    *,
    max_items: int = 100,
    smoke: bool = False,
    seed: int = 42,
    datasets: str = "n100",
    rag_corpus: str = "paper_t1",
    model_set: str = "research15",
    require_unsloth: bool = True,
    install_unsloth: bool = False,
    force: bool = False,
    output_dir: str = "/kaggle/working/n100_t1_pilot",
) -> int:
    """
    Notebook entry point (no ``kaggle_n100_t1_pilot`` import needed).

    Example (after pasting or importing this file)::

        kaggle_go(models=\"MediPhi\", smoke=True)
        kaggle_go(models=\"MediPhi\", max_items=100)
        kaggle_go(models=\"all\", max_items=100)   # all 15 in research15 set
    """
    ensure_eval_benchmarks_on_path()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("WANDB_DISABLED", "true")
    os.environ.setdefault("USE_UNSLOTH", "1")
    os.environ["GP_CORPUS"] = rag_corpus
    os.environ.pop("GP_RAG_PAPER_556", None)

    if not (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")):
        try:
            from kaggle_secrets import UserSecretsClient

            tok = UserSecretsClient().get_secret("HF_TOKEN")
            os.environ["HF_TOKEN"] = tok
            os.environ["HUGGING_FACE_HUB_TOKEN"] = tok
        except Exception as exc:
            print("WARNING: set HF_TOKEN secret:", exc, flush=True)

    rag = _find_kaggle_rag_dir()
    print("RAG dir:", rag, flush=True)
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    argv = [
        "run_vast_l4_benchmarks.py",
        "--model_set",
        model_set,
        "--models",
        models,
        "--datasets",
        datasets,
        "--configs",
        "all",
        "--max_items",
        str(int(max_items)),
        "--max_items_per_config",
        "--max_items_per_dataset",
        "--output_dir",
        str(output_dir),
        "--seed",
        str(int(seed)),
        "--rag_index_dir",
        str(rag),
        "--rag_corpus",
        rag_corpus,
        "--allow_non_l4",
        "--no_energy_reset",
    ]
    if require_unsloth:
        argv.append("--require_unsloth")
    if install_unsloth:
        argv.append("--install_unsloth")
    if smoke:
        argv.append("--smoke_test")
    if force:
        argv.append("--force")

    old = sys.argv[:]
    try:
        sys.argv = argv
        print("Running:", " ".join(argv), flush=True)
        return int(main())
    finally:
        sys.argv = old


if __name__ == "__main__":
    # Pasting this file into a Kaggle/Colab cell sets __name__=="__main__" but argv is
    # only the Jupyter ``-f kernel.json`` flag — do not auto-start the campaign.
    if _is_jupyter_kernel_launch():
        print(
            "run_vast_l4_benchmarks loaded (notebook).\n"
            "You ALSO need eval_benchmarks.py on disk (same folder or /kaggle/working).\n"
            "Then:\n"
            "  kaggle_go(models='MediPhi', smoke=True)\n"
            "  kaggle_go(models='MediPhi', max_items=100)",
            flush=True,
        )
    else:
        raise SystemExit(main())
