#!/usr/bin/env python3
"""
Kaggle standalone: 15 models × 7 datasets × n=100 × NoRAG/RAG · Unsloth 4-bit · T1 corpus.

Paste this ENTIRE file in ONE notebook cell (or upload and ``exec(open(...).read())``).
Does NOT need eval_benchmarks.py / run_vast_l4_benchmarks.py.

Attach:
  - updated rag-index (T1: chunks_paper_t1.jsonl + index_paper_t1.faiss, or chunks.jsonl + index.faiss)
  - optional rag-index-gold
Secrets: HF_TOKEN

Install — **ONE cell only**, then **Restart Session** (critical after numpy heal)::

    !pip uninstall -y torchao unsloth unsloth_zoo torchvision
    !pip install -q --force-reinstall "numpy==1.26.4"
    !pip install -q "transformers==4.47.1" "accelerate>=0.33" "bitsandbytes>=0.46.1"
    !pip install -q faiss-cpu "sentence-transformers==3.3.1" datasets sentencepiece protobuf

If you see ``_blas_supports_fpe`` — numpy is broken; the force-reinstall line above is required,
then Restart Session before pasting the runner.

Verify::

    import numpy, torch, transformers, bitsandbytes
    print(numpy.__version__, torch.__version__, transformers.__version__)

Then::

    import os
    os.environ["FORCE_BITSANDBYTES"] = "1"
    os.environ["GP_MODELS"] = "13-15"   # OpenBioLLM → Med42 (BioMistral done)
    # paste this entire runner file

Missing torchvision is OK. You want ``transformers model probe: MistralForCausalLM OK``.
Script falls back to bitsandbytes; Unsloth is optional and not required for this campaign.

Run: paste this entire file — default models **12–15** (BioMistral→Med42)::

    run_all(models=\"12-15\", max_items=100)

Already finished earlier batches (1–11): LLMs through Meerkat8B.
Aliases: ``12-15``, ``biomistral``, ``from_biomistral``.

Optional overrides before paste::

    import os
    os.environ['FORCE_BITSANDBYTES'] = '1'  # skip Unsloth (recommended)
    os.environ['FORCE_UNSLOTH'] = '1'       # require Unsloth (fail if missing)
    os.environ['GP_NO_HEAL'] = '1'         # skip auto heal
    os.environ['GP_SMOKE'] = '1'
    os.environ['GP_MODELS'] = '13-15'      # skip BioMistral if already done
    os.environ['GP_FORCE'] = '1'

Resume-safe: skips jobs whose CSV already exists.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
os.environ.setdefault("WANDB_DISABLED", "true")
os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("WANDB_SILENT", "true")
os.environ.setdefault("UNSLOTH_COMPILE_DISABLE", "1")
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
# Prefer Unsloth; set FORCE_BITSANDBYTES=1 to skip
os.environ.setdefault("FORCE_BITSANDBYTES", "0")

import csv
import gc
import importlib.util
import inspect
import json
import logging
import random
import re
import sys
import time
import types
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


# ─── wandb stub (Unsloth / TRL) ───────────────────────────────────────────────
def _stub_wandb_for_unsloth() -> None:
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
    wandb.init = lambda *a, **k: None
    wandb.login = lambda *a, **k: None
    wandb.run = None
    sys.modules["wandb"] = wandb
    sys.modules["wandb.data_types"] = data_types
    sys.modules["wandb.integration"] = integration
    sys.modules["wandb.integration.torch"] = integration_torch
    sys.modules["wandb.integration.torch.wandb_torch"] = wandb_torch
    sys.modules["wandb.sdk"] = sdk


def _prepare_kaggle_imports() -> None:
    for key in list(sys.modules):
        if key == "wandb" or key.startswith("wandb."):
            del sys.modules[key]
    try:
        import importlib.util as _iu
        import subprocess

        if _iu.find_spec("wandb") is not None:
            subprocess.run(
                [sys.executable, "-m", "pip", "uninstall", "-y", "wandb"],
                check=False,
                capture_output=True,
                timeout=120,
            )
            for key in list(sys.modules):
                if key == "wandb" or key.startswith("wandb."):
                    del sys.modules[key]
    except Exception:
        pass
    try:
        import importlib.util as _iu

        if _iu.find_spec("wandb") is not None:
            _stub_wandb_for_unsloth()
    except Exception:
        _stub_wandb_for_unsloth()


def _patch_inspect_getsource() -> None:
    """Fallback when Unsloth probes objects without Python source."""
    if getattr(inspect.getsource, "_gp_patched", False):
        return
    _orig = inspect.getsource

    def _safe_getsource(obj):  # type: ignore[no-untyped-def]
        try:
            return _orig(obj)
        except Exception:
            return (
                "# GP stub source for Unsloth/Kaggle\n"
                "fx_graph_cache = False\n"
                "triton = None\n"
            )

    _safe_getsource._gp_patched = True  # type: ignore[attr-defined]
    inspect.getsource = _safe_getsource  # type: ignore[assignment]


def _ensure_torch_inductor_config() -> None:
    """
    unsloth_zoo does inspect.getsource(torch._inductor.config).
    Some Kaggle torch builds lack ``config`` — inject a real file-backed module.
    """
    import torch as _torch

    ind = getattr(_torch, "_inductor", None)
    if ind is None:
        ind = types.ModuleType("torch._inductor")
        _torch._inductor = ind  # type: ignore[attr-defined]
        sys.modules["torch._inductor"] = ind

    cfg = getattr(ind, "config", None)
    if cfg is not None:
        try:
            inspect.getsource(cfg)
            return
        except Exception:
            pass

    stub_dir = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd()
    stub_path = stub_dir / "_gp_torch_inductor_config_stub.py"
    stub_path.write_text(
        "# Auto stub so Unsloth can inspect torch._inductor.config on Kaggle\n"
        "fx_graph_cache = False\n"
        "triton = None\n"
        "debug = False\n"
        "max_autotune = False\n",
        encoding="utf-8",
    )
    spec = importlib.util.spec_from_file_location("torch._inductor.config", stub_path)
    if spec is None or spec.loader is None:
        return
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ind.config = mod  # type: ignore[attr-defined]
    sys.modules["torch._inductor.config"] = mod


def _disable_transformers_flex_attention() -> None:
    """New transformers + old Kaggle torch flex_attention crash."""
    try:
        import transformers.utils.import_utils as iu

        iu.is_torch_flex_attn_available = lambda: False  # type: ignore[assignment]
    except Exception:
        pass


def _disable_sklearn_for_transformers() -> None:
    """
    transformers.generation optionally imports sklearn → scipy → numpy.testing.
    Broken numpy (_blas_supports_fpe) crashes that path; text LLM QA does not need sklearn.
    """
    try:
        import transformers.utils.import_utils as iu

        iu.is_sklearn_available = lambda: False  # type: ignore[assignment]
    except Exception:
        pass
    # Also hide sklearn from finders used before transformers patches apply
    os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")


def _heal_numpy_if_broken() -> bool:
    """Return True if a heal was attempted."""
    broken = False
    try:
        import numpy as np

        um = getattr(getattr(np, "_core", None), "_multiarray_umath", None)
        if um is not None and not hasattr(um, "_blas_supports_fpe"):
            broken = True
        # Touch a path that often fails when numpy is half-upgraded
        try:
            import numpy.testing  # noqa: F401
        except AttributeError as exc:
            if "_blas_supports_fpe" in str(exc):
                broken = True
    except Exception as exc:
        if "_blas_supports_fpe" in str(exc):
            broken = True
    if not broken:
        return False
    print(
        "Broken numpy detected (_blas_supports_fpe). "
        "Force-reinstalling numpy==1.26.4 …",
        flush=True,
    )
    _clear_modules(["numpy", "scipy", "sklearn", "transformers", "sentence_transformers"])
    _pip_install(["--force-reinstall", "numpy==1.26.4"], quiet=True)
    return True


def _patch_torch_int_dtypes(torch_mod: Any = None) -> None:
    """
    torchao / newer Unsloth touch torch.int1..int7 (PyTorch 2.6+).
    On torch 2.5.x (common Kaggle pin) that AttributeError breaks imports.
    Stub aliases so imports can proceed; real int1 kernels are not used in bnb path.
    """
    import torch as _t

    t = torch_mod or _t
    for name in ("int1", "int2", "int3", "int4", "int5", "int6", "int7"):
        if not hasattr(t, name):
            try:
                setattr(t, name, getattr(t, "int8"))
            except Exception:
                pass


def _pip_uninstall(pkgs: Sequence[str]) -> None:
    import subprocess

    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "uninstall", "-y", *pkgs],
            check=False,
            capture_output=True,
            timeout=180,
        )
    except Exception:
        pass


def _clear_modules(prefixes: Sequence[str]) -> None:
    for key in list(sys.modules):
        if any(key == p or key.startswith(p + ".") for p in prefixes):
            del sys.modules[key]


def _probe_transformers_models() -> Optional[str]:
    """Return None if OK, else the real underlying error string."""
    _disable_sklearn_for_transformers()
    _disable_transformers_flex_attention()
    try:
        from transformers.models.mistral.modeling_mistral import MistralForCausalLM  # noqa: F401

        return None
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"


def _probe_transformers_api() -> Optional[str]:
    """Catch sentence-transformers / remote-code API skew early."""
    _disable_sklearn_for_transformers()
    try:
        import transformers
        from transformers.utils import is_tf_available  # noqa: F401

        _ = is_tf_available()
    except Exception as exc:
        return f"is_tf_available: {type(exc).__name__}: {exc}"
    try:
        from transformers.utils import LossKwargs  # noqa: F401
    except Exception:
        pass
    try:
        ver = getattr(transformers, "__version__", "?")
        print(f"transformers version: {ver}", flush=True)
    except Exception:
        pass
    return None


def _heal_transformers_env(*, aggressive: bool = True) -> None:
    """
    Fix env breakage:
      numpy _blas_supports_fpe, is_tf_available / LossKwargs / SlidingWindowCache
    Prefer transformers==4.47.1 + numpy==1.26.4 for Kaggle text LLM path.
    """
    import subprocess

    import torch as _torch

    _patch_torch_int_dtypes(_torch)
    _heal_numpy_if_broken()
    _disable_sklearn_for_transformers()

    tv_ver = "absent"
    try:
        import torchvision as _tv

        tv_ver = getattr(_tv, "__version__", "?")
    except ModuleNotFoundError:
        print("torchvision not installed (OK for text-only)")
    except Exception as exc:
        print(f"torchvision import broken ({exc}) — removing for text-only path")
        _pip_uninstall(["torchvision"])
        _clear_modules(["torchvision"])
        tv_ver = "removed"

    print(
        f"Env: torch={getattr(_torch, '__version__', '?')} "
        f"cuda={getattr(_torch.version, 'cuda', None)} torchvision={tv_ver}",
        flush=True,
    )

    try:
        ver = str(getattr(_torch, "__version__", "0"))
        major_minor = tuple(int(x) for x in ver.split("+")[0].split(".")[:2])
        if major_minor < (2, 6):
            if importlib.util.find_spec("torchao") is not None:
                print("Uninstalling torchao (needs torch>=2.6 for int1 dtypes)")
                _pip_uninstall(["torchao"])
                _clear_modules(["torchao"])
    except Exception:
        pass

    # Soft fix first: skip sklearn path that triggers broken numpy.testing
    _disable_sklearn_for_transformers()
    _clear_modules(["transformers.generation", "sklearn", "scipy"])

    api_err = _probe_transformers_api()
    model_err = _probe_transformers_models()
    need_heal = api_err is not None or model_err is not None
    if not need_heal:
        print("transformers model probe: MistralForCausalLM OK")
        return

    if api_err:
        print(f"transformers API probe FAILED: {api_err}")
    if model_err:
        print(f"transformers model probe FAILED: {model_err}")
    if not aggressive:
        return

    numpy_msg = f"{api_err or ''}{model_err or ''}"
    if "_blas_supports_fpe" in numpy_msg or "numpy" in numpy_msg.lower():
        print("Healing numpy + transformers pin …")
        _clear_modules(
            [
                "numpy",
                "scipy",
                "sklearn",
                "transformers",
                "sentence_transformers",
                "accelerate",
            ]
        )
        try:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "-q",
                    "--force-reinstall",
                    "numpy==1.26.4",
                    "transformers==4.47.1",
                    "sentence-transformers==3.3.1",
                    "accelerate>=0.33,<1.3",
                ],
                check=False,
                capture_output=True,
                timeout=600,
            )
        except Exception as exc:
            print(f"pip heal warning: {exc}")
    else:
        print(
            "Healing: pin transformers==4.47.1 + sentence-transformers==3.3.1 "
            "(fixes is_tf_available / LossKwargs / SlidingWindowCache skew)."
        )
        _pip_uninstall(["torchao"])
        _clear_modules(
            ["torchvision", "torchao", "transformers", "sentence_transformers", "accelerate"]
        )
        try:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "-q",
                    "--force-reinstall",
                    "transformers==4.47.1",
                    "sentence-transformers==3.3.1",
                    "accelerate>=0.33,<1.3",
                ],
                check=False,
                capture_output=True,
                timeout=600,
            )
        except Exception as exc:
            print(f"pip heal warning: {exc}")

    _patch_torch_int_dtypes()
    _disable_sklearn_for_transformers()
    _disable_transformers_flex_attention()
    api_err2 = _probe_transformers_api()
    err2 = _probe_transformers_models()
    if api_err2 is None and err2 is None:
        print("Heal OK — transformers stack imports now")
    else:
        print(
            "Heal still failing. Run this cell, then Restart Session, then re-paste runner:\n"
            "  !pip uninstall -y torchao unsloth unsloth_zoo torchvision\n"
            "  !pip install -q --force-reinstall numpy==1.26.4\n"
            "  !pip install -q --force-reinstall transformers==4.47.1 "
            "sentence-transformers==3.3.1 'bitsandbytes>=0.46.1'\n"
            f"Underlying: api={api_err2} model={err2}"
        )


def _import_transformers_stack():
    _patch_torch_int_dtypes()
    _disable_sklearn_for_transformers()
    _disable_transformers_flex_attention()
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except Exception as exc:
        msg = str(exc)
        if "_blas_supports_fpe" in msg:
            print("numpy/sklearn import path broken — healing numpy and retrying …")
            _heal_numpy_if_broken()
            _disable_sklearn_for_transformers()
            _clear_modules(["transformers", "sklearn", "scipy", "numpy.testing"])
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        elif "TransformGetItemToIndex" in msg or "flex_attention" in msg:
            raise ImportError(
                "transformers too new for this Kaggle torch.\n"
                "Pin: !pip install -q transformers==4.47.1 then Restart Session."
            ) from exc
        else:
            raise
    probe = _probe_transformers_models()
    if probe is not None:
        if "_blas_supports_fpe" in probe:
            _heal_numpy_if_broken()
            _disable_sklearn_for_transformers()
            _clear_modules(["transformers", "sklearn", "scipy"])
            probe = _probe_transformers_models()
        if probe is not None:
            raise ImportError(
                "transformers is installed but model classes fail to import.\n"
                f"Underlying: {probe}\n"
                "Heal + Restart Session:\n"
                "  !pip install -q --force-reinstall numpy==1.26.4 transformers==4.47.1"
            )
    try:
        import bitsandbytes  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "Need bitsandbytes. !pip install -q -U 'bitsandbytes>=0.46.1' accelerate"
        ) from e
    return AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def _try_import_unsloth():
    """Return FastLanguageModel or raise."""
    _patch_inspect_getsource()
    _ensure_torch_inductor_config()
    import torch as _torch

    _patch_torch_int_dtypes(_torch)
    from unsloth import FastLanguageModel as _FLM

    return _FLM


def _pip_install(pkgs: Sequence[str], *, quiet: bool = True) -> None:
    import subprocess

    cmd = [sys.executable, "-m", "pip", "install"]
    if quiet:
        cmd.append("-q")
    cmd.extend(pkgs)
    try:
        subprocess.run(cmd, check=False, capture_output=True, timeout=600)
    except Exception as exc:
        print(f"pip install warning ({pkgs}): {exc}")


def _ensure_import(mod_name: str, pip_pkgs: Sequence[str]):
    """Import module; if missing, pip-install packages and retry."""
    try:
        return importlib.import_module(mod_name)
    except ModuleNotFoundError:
        print(f"Missing {mod_name} — installing {list(pip_pkgs)} …", flush=True)
        _pip_install(pip_pkgs)
        return importlib.import_module(mod_name)


_prepare_kaggle_imports()
warnings.filterwarnings("ignore")
logging.getLogger("transformers").setLevel(logging.ERROR)

import torch  # noqa: E402

_patch_torch_int_dtypes(torch)
_heal_transformers_env(aggressive=os.environ.get("GP_NO_HEAL", "0").strip() not in ("1", "true", "yes"))

_ensure_import("datasets", ["datasets"])
from datasets import load_dataset  # noqa: E402

faiss = _ensure_import("faiss", ["faiss-cpu"])  # noqa: E402
print("faiss loaded OK (AVX512/AVX2 warnings are harmless)")

FastLanguageModel = None  # type: ignore
USE_UNSLOTH = False
QUANT_BACKEND = "bitsandbytes_4bit"

_force_bnb = os.environ.get("FORCE_BITSANDBYTES", "0").strip().lower() in ("1", "true", "yes")
_force_unsloth = os.environ.get("FORCE_UNSLOTH", "0").strip().lower() in ("1", "true", "yes")

if _force_bnb and not _force_unsloth:
    print("FORCE_BITSANDBYTES=1 — skipping Unsloth")
else:
    try:
        FastLanguageModel = _try_import_unsloth()
        USE_UNSLOTH = True
        QUANT_BACKEND = "unsloth_4bit"
        print("Quantization backend: Unsloth 4-bit OK")
    except Exception as _unsloth_exc:
        msg = f"{type(_unsloth_exc).__name__}: {_unsloth_exc}"
        print(f"Unsloth import failed ({msg})")
        if _force_unsloth:
            raise RuntimeError(
                "FORCE_UNSLOTH=1 but Unsloth failed. Prefer stable bnb install cell "
                "(see file docstring), or upgrade torch>=2.6 for Unsloth+torchao.\n"
                "Then Restart Session."
            ) from _unsloth_exc
        print("Falling back to bitsandbytes 4-bit")

if not USE_UNSLOTH:
    _import_transformers_stack()
    print("Quantization backend: bitsandbytes 4-bit (transformers OK)")

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIG — 15 models · 7 datasets · n=100 · T1 Retrieval
# ═══════════════════════════════════════════════════════════════════════════════
RESEARCH_15_MODELS: List[Dict[str, str]] = [
    # 5 general LLMs
    {"id": "meta-llama/Llama-3.1-8B-Instruct", "short": "Llama31_8B", "family": "llm"},
    {"id": "mistralai/Mistral-7B-Instruct-v0.3", "short": "Mistral7B", "family": "llm"},
    {"id": "google/gemma-2-9b-it", "short": "Gemma2_9B", "family": "llm"},
    {"id": "Qwen/Qwen2.5-7B-Instruct", "short": "Qwen25_7B", "family": "llm"},
    {"id": "meta-llama/Llama-3.2-3B-Instruct", "short": "Llama32_3B", "family": "llm"},
    # 10 medical SLMs
    {"id": "internistai/base-7b-v0.2", "short": "Internist7B", "family": "slm"},
    {"id": "microsoft/MediPhi-Instruct", "short": "MediPhi", "family": "slm"},
    {"id": "google/medgemma-4b-it", "short": "MedGemma4B", "family": "slm"},
    {"id": "google/medgemma-1.5-4b-it", "short": "MedGemma15_4B", "family": "slm"},
    {"id": "dmis-lab/meerkat-7b-v1.0", "short": "Meerkat7B", "family": "slm"},
    {"id": "dmis-lab/llama-3-meerkat-8b-v1.0", "short": "Meerkat8B", "family": "slm"},
    {"id": "BioMistral/BioMistral-7B-DARE", "short": "BioMistral7B", "family": "slm"},
    {"id": "aaditya/Llama3-OpenBioLLM-8B", "short": "OpenBioLLM8B", "family": "slm"},
    {"id": "HPAI-BSC/Qwen2.5-Aloe-Beta-7B", "short": "AloeBeta7B", "family": "slm"},
    {"id": "m42-health/Llama3-Med42-8B", "short": "Med42v2_8B", "family": "slm"},
]

# Prefer Unsloth 4-bit Hub ids when available (faster on T4)
UNSLOTH_ALIASES: Dict[str, str] = {
    "meta-llama/Llama-3.1-8B-Instruct": "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
    "meta-llama/Llama-3.2-3B-Instruct": "unsloth/Llama-3.2-3B-Instruct-bnb-4bit",
    "mistralai/Mistral-7B-Instruct-v0.3": "unsloth/mistral-7b-instruct-v0.3-bnb-4bit",
    "google/gemma-2-9b-it": "unsloth/gemma-2-9b-it-bnb-4bit",
    "Qwen/Qwen2.5-7B-Instruct": "unsloth/Qwen2.5-7B-Instruct-bnb-4bit",
}

# Earlier batches done on Kaggle (models 1–11): LLMs … Meerkat8B
# Default campaign continues models 12–15 (1-based): BioMistral7B … Med42
DONE_BATCH1_SHORTS = {
    "Llama31_8B",
    "Mistral7B",
    "Gemma2_9B",
    "Qwen25_7B",
    "Llama32_3B",
    "Internist7B",
    "MediPhi",
    "MedGemma4B",
    "MedGemma15_4B",
    "Meerkat7B",
    "Meerkat8B",
}


def _select_models_by_range(spec: str) -> Optional[List[Dict[str, str]]]:
    """Parse '12-15', '6-15', 'biomistral', 'remaining' → model list (1-based inclusive)."""
    raw = (spec or "").strip().lower()
    n = len(RESEARCH_15_MODELS)
    # BioMistral7B is model #12 (1-based) → OpenBioLLM, Aloe, Med42
    if raw in ("biomistral", "from_biomistral", "biomistral7b+", "12+", "batch3"):
        return list(RESEARCH_15_MODELS[11:])  # BioMistral7B … Med42
    if raw in ("remaining", "rest", "batch2"):
        # Legacy: MediPhi … Med42 (models 7–15)
        return list(RESEARCH_15_MODELS[6:])
    m = re.fullmatch(r"(\d+)\s*-\s*(\d+)", raw)
    if not m:
        return None
    lo, hi = int(m.group(1)), int(m.group(2))
    if lo < 1 or hi > n or lo > hi:
        raise ValueError(f"Model range {raw!r} out of bounds (valid 1-{n})")
    return list(RESEARCH_15_MODELS[lo - 1 : hi])


DATASET_NAMES = [
    "medqa",
    "pubmedqa",
    "mmlu_med",
    "medmcqa",
    "careqa",
    "medbullets",
    "medquad",
]

MAX_SEQ_LEN = 2048
MCQ_MAX_NEW_TOKENS = 32
PUBMEDQA_MAX_NEW_TOKENS = 40
MEDQUAD_MAX_NEW_TOKENS = 96
SUBSET_SEED = 42
OUTPUT_DIR = "/kaggle/working/n100_t1_15x7"
DATASET_CACHE_DIR = "/kaggle/working/benchmark_datasets"

# Retrieval corpus: prefer T1 (~5500), then primary, then paper_556
RAG_PRIMARY_VARIANT = os.environ.get("RAG_PRIMARY_VARIANT", "paper_t1").strip().lower()
STRICT_KAGGLE_RAG = os.environ.get("STRICT_KAGGLE_RAG", "0").strip().lower() not in ("0", "false", "no")
USE_RAG = True
# If RAG index missing, still run NoRAG (do not null the whole campaign)
REQUIRE_RAG = os.environ.get("REQUIRE_RAG", "0").strip().lower() in ("1", "true", "yes")
# NoRAG + RAG for every dataset when index is available
RAG_DATASETS = set(DATASET_NAMES)

KAGGLE_RAG_PRIMARY = "/kaggle/input/datasets/sifatali008/rag-index"
KAGGLE_RAG_GOLD = "/kaggle/input/datasets/sifatali008/rag-index-gold"
RAG_WORK_DIR = "/kaggle/working/rag_index"
RAG_GOLD_WORK_DIR = "/kaggle/working/rag_index_gold"
RAG_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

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

_rag_init_done = False
_rag_embedder = None
_rag_index = None
_rag_chunks: List[Dict[str, Any]] = []
_rag_gold_index = None
_rag_gold_chunks: List[Dict[str, Any]] = []
_rag_gold_ready = False


def _hf_token() -> None:
    if os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        return
    try:
        from kaggle_secrets import UserSecretsClient

        tok = UserSecretsClient().get_secret("HF_TOKEN")
        os.environ["HF_TOKEN"] = tok
        os.environ["HUGGING_FACE_HUB_TOKEN"] = tok
    except Exception as exc:
        print("WARNING: HF_TOKEN:", exc)


# Models whose Hub cards require custom modeling code. Prefer False for Llama/Qwen/Mistral
# so stale remote files do not import removed symbols (LossKwargs, SlidingWindowCache).
NEED_TRUST_REMOTE_CODE: Set[str] = {
    "microsoft/MediPhi-Instruct",
    "google/medgemma-4b-it",
    "google/medgemma-1.5-4b-it",
}


def _resolve_model_id(hf_id: str) -> str:
    # Unsloth pre-quantized ids only when Unsloth backend is active
    if USE_UNSLOTH:
        return UNSLOTH_ALIASES.get(hf_id, hf_id)
    # Strip unsloth/…-bnb-4bit alias → base Hub id for bitsandbytes load
    if hf_id.startswith("unsloth/") and hf_id.endswith("-bnb-4bit"):
        # Prefer original catalog id; caller usually passes meta["id"]
        return hf_id
    return hf_id


def _load_model_and_tokenizer(model_id: str):
    """Load with Unsloth if available, else transformers + bitsandbytes 4-bit."""
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if USE_UNSLOTH and FastLanguageModel is not None:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_id,
            max_seq_length=MAX_SEQ_LEN,
            load_in_4bit=True,
            dtype=None,
            token=token,
        )
        FastLanguageModel.for_inference(model)
        return model, tokenizer, "unsloth_4bit"

    AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig = _import_transformers_stack()

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    use_remote = model_id in NEED_TRUST_REMOTE_CODE
    trust_order = [True, False] if use_remote else [False, True]

    last_exc: Optional[BaseException] = None
    healed = False
    for trust_remote in trust_order:
        tok_kw: Dict[str, Any] = {"trust_remote_code": trust_remote}
        model_kw: Dict[str, Any] = {
            "quantization_config": bnb,
            "device_map": "auto",
            "trust_remote_code": trust_remote,
            "torch_dtype": torch.float16,
        }
        if token:
            tok_kw["token"] = token
            model_kw["token"] = token

        for attempt in range(1, 4):
            try:
                print(
                    f"Loading {model_id} (trust_remote_code={trust_remote}, attempt {attempt})",
                    flush=True,
                )
                tokenizer = AutoTokenizer.from_pretrained(model_id, **tok_kw)
                model = AutoModelForCausalLM.from_pretrained(model_id, **model_kw)
                model.eval()
                return model, tokenizer, "bitsandbytes_4bit"
            except Exception as exc:
                last_exc = exc
                msg = f"{type(exc).__name__}: {exc}"
                api_break = any(
                    s in msg
                    for s in (
                        "is_tf_available",
                        "LossKwargs",
                        "SlidingWindowCache",
                        "Could not import module",
                        "Are this object's requirements",
                    )
                )
                if api_break and not healed:
                    print(f"Transformers API/remote-code break while loading {model_id}: {msg}")
                    _heal_transformers_env(aggressive=True)
                    healed = True
                    AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig = (
                        _import_transformers_stack()
                    )
                    bnb = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_compute_dtype=torch.float16,
                    )
                    model_kw["quantization_config"] = bnb
                    continue
                if any(
                    s in msg
                    for s in (
                        "Temporary failure in name resolution",
                        "Name or service not known",
                        "ConnectError",
                        "ConnectionError",
                        "Failed to resolve",
                    )
                ):
                    wait = min(30, 2**attempt)
                    print(f"HF network/DNS error (attempt {attempt}/3), sleep {wait}s: {exc}")
                    time.sleep(wait)
                    continue
                # try next trust_remote setting
                print(f"Load failed (trust_remote_code={trust_remote}): {msg}")
                break
    assert last_exc is not None
    raise last_exc


def _file_ok(path: str, *, min_bytes: int = 65) -> bool:
    try:
        return os.path.isfile(path) and os.path.getsize(path) >= min_bytes
    except OSError:
        return False


def _norm_path(p: str) -> str:
    return p.replace("\\", "/").lower()


# ─── RAG discovery (T1 → primary → 556) ───────────────────────────────────────
def _pair_in_dir(root: str) -> Optional[Tuple[str, str]]:
    if not root or not os.path.isdir(root):
        return None
    variant = RAG_PRIMARY_VARIANT
    if "gold" in _norm_path(root):
        order = (("index.faiss", "chunks.jsonl"),)
    elif variant in ("paper_t1", "t1", "paper-t1"):
        order = (
            ("index_paper_t1.faiss", "chunks_paper_t1.jsonl"),
            ("index.faiss", "chunks.jsonl"),
            ("index_paper_556.faiss", "chunks_paper_556.jsonl"),
        )
    elif variant in ("paper_556", "paper", "556"):
        order = (
            ("index_paper_556.faiss", "chunks_paper_556.jsonl"),
            ("index.faiss", "chunks.jsonl"),
        )
    else:
        order = (
            ("index.faiss", "chunks.jsonl"),
            ("index_paper_t1.faiss", "chunks_paper_t1.jsonl"),
            ("index_paper_556.faiss", "chunks_paper_556.jsonl"),
        )
    for idx_name, chunk_name in order:
        ip, cp = os.path.join(root, idx_name), os.path.join(root, chunk_name)
        if _file_ok(ip) and os.path.isfile(cp):
            return ip, cp
    return None


def _find_rag_roots() -> List[str]:
    roots: List[str] = []
    for cand in (
        KAGGLE_RAG_PRIMARY,
        "/kaggle/input/sifatali008/rag-index",
        "/kaggle/input/datasets/sifatali008/rag-index",
        "/kaggle/input/datasets/salmashopna/rag-index",
        "/kaggle/input/datasets/fahim220/rag-index",
        "/kaggle/input/rag-index",
        RAG_WORK_DIR,
    ):
        if cand and cand not in roots:
            roots.append(cand)
    kin = "/kaggle/input"
    if os.path.isdir(kin):
        # Kaggle often mounts as /kaggle/input/<slug>/...
        try:
            for name in os.listdir(kin):
                p = os.path.join(kin, name)
                if os.path.isdir(p) and "rag" in name.lower() and "gold" not in name.lower():
                    if p not in roots:
                        roots.append(p)
        except OSError:
            pass
        for walk_root, _dirs, files in os.walk(kin, followlinks=True):
            if "gold" in _norm_path(walk_root):
                continue
            if any(
                f in files
                for f in (
                    "index_paper_t1.faiss",
                    "chunks_paper_t1.jsonl",
                    "index.faiss",
                    "index_paper_556.faiss",
                )
            ):
                if walk_root not in roots:
                    roots.append(walk_root)
    return roots


def diagnose_rag() -> Dict[str, Any]:
    """Print / return what RAG files are visible under /kaggle/input."""
    info: Dict[str, Any] = {"input_exists": os.path.isdir("/kaggle/input"), "roots": [], "pair": None}
    if info["input_exists"]:
        try:
            info["input_children"] = sorted(os.listdir("/kaggle/input"))
        except OSError as exc:
            info["input_children"] = [str(exc)]
    roots = _find_rag_roots()
    info["roots"] = roots
    pair = _find_rag_files(gold=False)
    info["pair"] = list(pair) if pair else None
    gold = _find_rag_files(gold=True)
    info["gold_pair"] = list(gold) if gold else None
    print("RAG diagnose:", json.dumps(info, indent=2))
    return info


def _find_rag_files(*, gold: bool = False) -> Optional[Tuple[str, str]]:
    if gold:
        for root in (
            KAGGLE_RAG_GOLD,
            "/kaggle/input/sifatali008/rag-index-gold",
            "/kaggle/input/datasets/salmashopna/rag-index-gold",
            RAG_GOLD_WORK_DIR,
        ):
            if not root:
                continue
            ip, cp = os.path.join(root, "index.faiss"), os.path.join(root, "chunks.jsonl")
            if _file_ok(ip) and os.path.isfile(cp):
                return os.path.abspath(ip), os.path.abspath(cp)
        if os.path.isdir("/kaggle/input"):
            for walk_root, _d, files in os.walk("/kaggle/input", followlinks=True):
                if "gold" not in _norm_path(walk_root):
                    continue
                if "index.faiss" in files and "chunks.jsonl" in files:
                    ip = os.path.join(walk_root, "index.faiss")
                    cp = os.path.join(walk_root, "chunks.jsonl")
                    if _file_ok(ip):
                        return os.path.abspath(ip), os.path.abspath(cp)
        return None
    for root in _find_rag_roots():
        pair = _pair_in_dir(root)
        if pair:
            return os.path.abspath(pair[0]), os.path.abspath(pair[1])
    return None


def _stage_rag_files(index_path: str, chunks_path: str, dest_dir: str) -> Tuple[str, str]:
    import shutil

    os.makedirs(dest_dir, exist_ok=True)
    dest_ip = os.path.join(dest_dir, os.path.basename(index_path))
    dest_cp = os.path.join(dest_dir, os.path.basename(chunks_path))
    if not os.path.isfile(dest_ip) or os.path.getsize(dest_ip) != os.path.getsize(index_path):
        shutil.copy2(index_path, dest_ip)
    if not os.path.isfile(dest_cp) or os.path.getsize(dest_cp) != os.path.getsize(chunks_path):
        shutil.copy2(chunks_path, dest_cp)
    return os.path.abspath(dest_ip), os.path.abspath(dest_cp)


def _load_embedder():
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as exc:
        _heal_transformers_env(aggressive=True)
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as exc2:
            raise RuntimeError(
                "sentence-transformers import failed (same root cause as MistralForCausalLM — "
                "broken transformers/torchvision). RAG files are present; env is not.\n"
                "Heal + Restart:\n"
                "  !pip uninstall -y torchao torchvision\n"
                "  !pip install -q 'transformers>=4.46.0,<4.52' 'sentence-transformers>=3.0'\n"
                f"Errors: {exc} | {exc2}"
            ) from exc2
    return SentenceTransformer(RAG_EMBED_MODEL, device="cpu")


def _load_rag_corpus(index_path: str, chunks_path: str):
    index = faiss.read_index(index_path)
    chunks: List[Dict[str, Any]] = []
    with open(chunks_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return index, chunks


def _init_rag() -> bool:
    global _rag_init_done, _rag_index, _rag_chunks, _rag_embedder
    global _rag_gold_index, _rag_gold_chunks, _rag_gold_ready, USE_RAG

    if _rag_init_done:
        return True
    pair = _find_rag_files(gold=False)
    if not pair:
        print("RAG primary NOT FOUND — attach updated rag-index (T1)")
        USE_RAG = False
        return False
    src_ip, src_cp = pair
    index_path, chunks_path = _stage_rag_files(src_ip, src_cp, RAG_WORK_DIR)
    try:
        _rag_index, _rag_chunks = _load_rag_corpus(index_path, chunks_path)
        _rag_embedder = _load_embedder()
        print(f"RAG primary: {len(_rag_chunks)} chunks | {index_path}")
        gold = _find_rag_files(gold=True)
        if gold:
            g_ip, g_cp = _stage_rag_files(gold[0], gold[1], RAG_GOLD_WORK_DIR)
            _rag_gold_index, _rag_gold_chunks = _load_rag_corpus(g_ip, g_cp)
            _rag_gold_ready = True
            print(f"RAG gold: {len(_rag_gold_chunks)} chunks | {g_ip}")
        _rag_init_done = True
        return True
    except Exception as exc:
        print(
            f"RAG init failed (index WAS found at {pair}): {exc}\n"
            "Note: this is usually transformers/sentence-transformers env breakage, "
            "not a missing rag-index dataset."
        )
        USE_RAG = False
        return False


def _search_rag(query: str, index, chunks: List[Dict[str, Any]], top_k: int = 3) -> Optional[str]:
    if index is None or _rag_embedder is None or not chunks:
        return None
    emb = _rag_embedder.encode(query)
    import numpy as np

    emb = np.asarray(emb, dtype="float32").reshape(1, -1)
    faiss.normalize_L2(emb)
    _D, idxs = index.search(emb, k=min(top_k, len(chunks)))
    parts: List[str] = []
    for rank, idx in enumerate(idxs[0], start=1):
        if idx < 0 or idx >= len(chunks):
            continue
        chunk = chunks[int(idx)]
        parts.append(
            f"[{rank}] {chunk.get('title', 'Untitled')}\n"
            f"Source: {chunk.get('source', 'Unknown')}\n"
            f"{chunk.get('text', '')}"
        )
    return "\n\n".join(parts) if parts else None


def get_rag_context(query: str, dataset_name: str = "") -> Optional[str]:
    if not USE_RAG or not _rag_init_done:
        return None
    if dataset_name and dataset_name not in RAG_DATASETS:
        return None
    # PubMedQA prefers gold index when attached
    if dataset_name == "pubmedqa" and _rag_gold_ready and _rag_gold_index is not None:
        ctx = _search_rag(query, _rag_gold_index, _rag_gold_chunks)
        if ctx:
            return ctx
    try:
        return _search_rag(query, _rag_index, _rag_chunks)
    except Exception as exc:
        print(f"RAG retrieval failed: {exc}")
        return None


# ─── Dataset loaders ──────────────────────────────────────────────────────────
def _flatten_pubmed_context(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, dict):
        ctxs = raw.get("contexts")
        if isinstance(ctxs, list) and ctxs:
            return "\n\n".join(str(c).strip() for c in ctxs if c)
        return str(raw.get("context") or "").strip()
    if isinstance(raw, (list, tuple)):
        return "\n\n".join(str(c).strip() for c in raw if c)
    raw_s = str(raw).strip()
    if not raw_s:
        return ""
    if raw_s.startswith("{") and "contexts" in raw_s:
        try:
            import ast

            obj = ast.literal_eval(raw_s)
            ctxs = obj.get("contexts") if isinstance(obj, dict) else None
            if isinstance(ctxs, list) and ctxs:
                return "\n\n".join(str(c).strip() for c in ctxs if c)
        except Exception:
            pass
    return raw_s


def _normalize_pubmed_label(text: str) -> str:
    t = (text or "").lower().strip()
    if t in {"yes", "no", "maybe"}:
        return t
    m = re.match(r"^(yes|no|maybe)\b", t)
    return m.group(1) if m else "maybe"


def _sample(rows: List[Dict[str, Any]], n: int, seed: int) -> List[Dict[str, Any]]:
    if n <= 0 or len(rows) <= n:
        return rows
    return random.Random(seed).sample(rows, n)


def _load_medqa(n: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for split in ("validation", "test", "train"):
        if len(rows) >= max(n * 3, n):
            break
        try:
            ds = load_dataset("nnilayy/medqa-usmle", split=split)
        except Exception:
            continue
        for row in ds:
            q = " ".join(p for p in (row.get("sent1", ""), row.get("sent2", "")) if p).strip()
            choices = [str(row.get(f"ending{i}", "") or "") for i in range(4)]
            if not q or not all(c.strip() for c in choices):
                continue
            rid = str(row.get("id", "")) or f"{split}:{q[:80]}"
            if rid in seen:
                continue
            seen.add(rid)
            rows.append(
                {
                    "id": rid,
                    "question": q,
                    "choices": choices,
                    "answer": chr(ord("A") + int(row.get("label", 0))),
                    "kind": "mcq",
                }
            )
    return _sample(rows, n, SUBSET_SEED)


def _load_pubmedqa(n: int) -> List[Dict[str, Any]]:
    """
    Newer huggingface_hub requires namespace/name — bare ``pubmed_qa`` raises HfUriError.
    Prefer ``qiaojin/PubMedQA`` (same pqa_labeled / pqa_artificial configs).
    """
    by_id: Dict[str, Dict[str, Any]] = {}
    labeled = None
    last_err: Optional[BaseException] = None
    used_repo = ""
    for repo in ("qiaojin/PubMedQA", "qiaojin/pubmed_qa"):
        try:
            labeled = load_dataset(repo, "pqa_labeled", split="train")
            used_repo = repo
            print(f"   PubMedQA from {repo}")
            break
        except Exception as exc:
            last_err = exc
            labeled = None
    if labeled is None:
        raise RuntimeError(
            f"PubMedQA load failed. Use qiaojin/PubMedQA. Last error: {last_err}"
        )

    for row in labeled:
        q = str(row.get("question") or "").strip()
        dec = _normalize_pubmed_label(str(row.get("final_decision") or ""))
        if not q or not dec:
            continue
        pid = str(row.get("pubid", row.get("id", "")))
        by_id[f"labeled_{pid}"] = {
            "id": f"labeled_{pid}",
            "question": q,
            "choices": [],
            "answer": dec,
            "context": _flatten_pubmed_context(row.get("context")),
            "kind": "pubmedqa",
        }
    if len(by_id) < n:
        artificial = None
        for repo in (used_repo, "qiaojin/PubMedQA", "qiaojin/pubmed_qa"):
            if not repo:
                continue
            try:
                artificial = load_dataset(repo, "pqa_artificial", split="train")
                break
            except Exception:
                continue
        if artificial is not None:
            idxs = list(range(len(artificial)))
            random.Random(SUBSET_SEED).shuffle(idxs)
            for i in idxs:
                if len(by_id) >= n * 2:
                    break
                row = artificial[i]
                q = str(row.get("question") or "").strip()
                dec = _normalize_pubmed_label(str(row.get("final_decision") or ""))
                if not q or not dec:
                    continue
                pid = str(row.get("pubid", i))
                key = f"artificial_{pid}"
                if key in by_id:
                    continue
                by_id[key] = {
                    "id": key,
                    "question": q,
                    "choices": [],
                    "answer": dec,
                    "context": _flatten_pubmed_context(row.get("context")),
                    "kind": "pubmedqa",
                }
    return _sample(list(by_id.values()), n, SUBSET_SEED)


def _load_mmlu_med(n: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for split in ("test", "validation", "dev"):
        for subj in _MMLU_SUBJECTS:
            if len(rows) >= n * 3:
                break
            try:
                ds = load_dataset("cais/mmlu", subj, split=split)
            except Exception:
                continue
            for i, row in enumerate(ds):
                q = str(row.get("question") or "").strip()
                choices = [str(c) for c in row.get("choices", [])]
                ans = row.get("answer", 0)
                label = ans.strip().upper()[:1] if isinstance(ans, str) else chr(ord("A") + int(ans))
                if not q or len(choices) < 2:
                    continue
                rid = f"{subj}_{split}_{i}"
                if rid in seen:
                    continue
                seen.add(rid)
                rows.append(
                    {"id": rid, "question": q, "choices": choices, "answer": label, "kind": "mcq"}
                )
    return _sample(rows, n, SUBSET_SEED)


def _medmcqa_letter(row: Dict[str, Any]) -> str:
    cop = row.get("cop")
    if cop is None:
        return "A"
    try:
        return chr(ord("A") + int(cop) - 1) if int(cop) >= 1 else chr(ord("A") + int(cop))
    except Exception:
        return str(cop).upper()[:1] or "A"


def _load_medmcqa(n: int) -> List[Dict[str, Any]]:
    ds = None
    for repo in ("openlifescienceai/medmcqa",):
        for split in ("validation", "train"):
            try:
                ds = load_dataset(repo, split=split)
                break
            except Exception:
                continue
        if ds is not None:
            break

    if ds is None:
        print("MedMCQA unavailable")
        return []
    rows: List[Dict[str, Any]] = []
    for i, row in enumerate(ds):
        q = str(row.get("question") or "").strip()
        choices = [str(row.get(k) or "") for k in ("opa", "opb", "opc", "opd")]
        if not q or not all(c.strip() for c in choices):
            continue
        rows.append(
            {
                "id": str(row.get("id") or f"medmcqa_{i}"),
                "question": q,
                "choices": choices,
                "answer": _medmcqa_letter(row),
                "kind": "mcq",
            }
        )
    return _sample(rows, n, SUBSET_SEED + 1)


def _load_careqa(n: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for config in ("CareQA_en", "CareQA_en_open", None):
        try:
            if config:
                ds = load_dataset("HPAI-BSC/CareQA", config, split="test")
            else:
                ds = load_dataset("HPAI-BSC/CareQA", split="test")
        except Exception:
            try:
                if config:
                    ds = load_dataset("HPAI-BSC/CareQA", config, split="train")
                else:
                    continue
            except Exception:
                continue
        for i, row in enumerate(ds):
            q = str(row.get("question") or row.get("Question") or "").strip()
            if not q:
                continue
            opts = row.get("options") or row.get("choices") or []
            if isinstance(opts, dict):
                choices = [str(opts.get(k, "")) for k in ("A", "B", "C", "D")]
            elif isinstance(opts, list):
                choices = [str(c) for c in opts[:4]]
            else:
                choices = [str(row.get(k) or "") for k in ("opa", "opb", "opc", "opd")]
            ans = str(row.get("answer") or row.get("correct_answer") or row.get("label") or "").strip()
            if ans.isdigit():
                ans = chr(ord("A") + int(ans))
            ans = ans.upper()[:1] if ans else "A"
            if len(choices) < 2:
                continue
            rows.append(
                {
                    "id": str(row.get("id") or f"careqa_{i}"),
                    "question": q,
                    "choices": choices,
                    "answer": ans,
                    "kind": "mcq",
                }
            )
        if rows:
            break
    if not rows:
        print("CareQA unavailable — skipping")
        return []
    return _sample(rows, n, SUBSET_SEED + 2)


def _load_medbullets(n: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for repo, split in (
        ("medbullets/medbullets", "train"),
        ("JesseLiu/medbullets", "train"),
        ("BlenderBot/Medbullets", "train"),
    ):
        try:
            ds = load_dataset(repo, split=split)
        except Exception:
            continue
        for i, row in enumerate(ds):
            q = str(row.get("question") or row.get("Question") or "").strip()
            opts = row.get("options") or row.get("choices") or []
            if isinstance(opts, dict):
                choices = [str(opts.get(k, "")) for k in ("A", "B", "C", "D", "E") if opts.get(k)]
            elif isinstance(opts, list):
                choices = [str(c) for c in opts[:5]]
            else:
                choices = [
                    str(row.get(k) or "")
                    for k in ("opa", "opb", "opc", "opd", "ope")
                    if row.get(k)
                ]
            ans = str(row.get("answer") or row.get("correct_answer") or row.get("label") or "").strip()
            if ans.isdigit():
                ans = chr(ord("A") + int(ans))
            ans = ans.upper()[:1] if ans else "A"
            if not q or len(choices) < 2:
                continue
            rows.append(
                {
                    "id": str(row.get("id") or f"medbullets_{i}"),
                    "question": q,
                    "choices": choices,
                    "answer": ans,
                    "kind": "mcq",
                }
            )
        if rows:
            break
    if not rows:
        print("Medbullets unavailable — skipping")
        return []
    return _sample(rows, n, SUBSET_SEED + 3)


def _load_medquad(n: int) -> List[Dict[str, Any]]:
    try:
        ds = load_dataset("keivalya/MedQuad-MedicalQnADataset", split="train")
    except Exception as ex:
        print(f"MedQuAD unavailable: {ex}")
        return []
    rows: List[Dict[str, Any]] = []
    for i, row in enumerate(ds):
        q = str(row.get("Question") or row.get("question") or "").strip()
        a = str(row.get("Answer") or row.get("answer") or "").strip()
        if len(q) < 8 or len(a) < 20:
            continue
        rows.append(
            {
                "id": f"medquad_{i}",
                "question": q,
                "choices": [],
                "answer": a,
                "kind": "faq",
            }
        )
    return _sample(rows, n, SUBSET_SEED + 4)


def load_dataset_items(name: str, n: int) -> Tuple[List[Dict[str, Any]], List[str]]:
    loaders = {
        "medqa": _load_medqa,
        "pubmedqa": _load_pubmedqa,
        "mmlu_med": _load_mmlu_med,
        "medmcqa": _load_medmcqa,
        "careqa": _load_careqa,
        "medbullets": _load_medbullets,
        "medquad": _load_medquad,
    }
    if name not in loaders:
        raise ValueError(name)
    print(f"   Loading {name} (n={n}) ...", flush=True)
    try:
        rows = loaders[name](n)
    except Exception as exc:
        print(f"   FAILED loading {name}: {type(exc).__name__}: {exc}")
        return [], []
    items = rows
    labels = [str(r.get("answer") or "") for r in rows]
    print(f"   {name}: {len(items)} items", flush=True)
    return items, labels


# ─── Prompts / generation ─────────────────────────────────────────────────────
def _build_mcq_prompt(question: str, choices: List[str], context: str = "", use_rag: bool = False) -> str:
    options = "\n".join(f"{chr(ord('A') + i)}. {c}" for i, c in enumerate(choices))
    if use_rag and context and len(context.strip()) > 50:
        return (
            "Use the following medical reference to help answer the question.\n\n"
            f"Reference:\n{context.strip()}\n\n"
            f"Question: {question}\n\nOptions:\n{options}\n\n{_MCQ_TAIL}"
        )
    return f"Question: {question}\n\nOptions:\n{options}\n\n{_MCQ_TAIL}"


def _build_pubmedqa_prompt(question: str, context: str, rag_context: str = "") -> str:
    suffix = (
        "Answer with exactly one word: yes, no, or maybe. "
        "Do not explain.\n\nFinal answer (yes, no, or maybe):"
    )
    if context.strip():
        base = (
            "Read the biomedical abstract below, then answer the question.\n\n"
            f"Abstract:\n{context.strip()}\n\nQuestion: {question}\n\n{suffix}"
        )
    else:
        base = f"{question}\n\n{suffix}"
    if rag_context and len(rag_context.strip()) > 50:
        return (
            "Additional retrieved references:\n"
            f"{rag_context.strip()}\n\n{base}"
        )
    return base


def _build_faq_prompt(question: str, rag_context: str = "", use_rag: bool = False) -> str:
    if use_rag and rag_context and len(rag_context.strip()) > 50:
        return (
            "Use the medical reference below to answer briefly (2–4 sentences).\n\n"
            f"Reference:\n{rag_context.strip()}\n\n"
            f"Question: {question}\n\nShort answer:"
        )
    return f"Answer this medical FAQ briefly (2–4 sentences).\n\nQuestion: {question}\n\nShort answer:"


def build_prompt(item: Dict[str, Any], dataset_name: str, *, use_rag: bool, rag_context: Optional[str]) -> str:
    kind = item.get("kind") or ("mcq" if item.get("choices") else "faq")
    if kind == "pubmedqa" or dataset_name == "pubmedqa":
        return _build_pubmedqa_prompt(item["question"], item.get("context", ""), rag_context or "")
    if kind == "faq" or dataset_name == "medquad":
        return _build_faq_prompt(item["question"], rag_context or "", use_rag=use_rag)
    return _build_mcq_prompt(
        item["question"], item.get("choices") or [], context=rag_context or "", use_rag=use_rag
    )


def _text_tokenizer(tokenizer):
    inner = getattr(tokenizer, "tokenizer", None)
    if inner is not None and callable(getattr(inner, "encode", None)):
        return inner
    return tokenizer


def _is_gemma_family(name: str) -> bool:
    low = (name or "").lower()
    return "gemma" in low or "medgemma" in low


def _format_for_model(tokenizer, user_content: str) -> str:
    messages = [{"role": "user", "content": user_content}]
    enc_tok = _text_tokenizer(tokenizer)
    tmpl = getattr(enc_tok, "chat_template", None) or getattr(tokenizer, "chat_template", None)
    name = str(getattr(enc_tok, "name_or_path", "") or "")
    if tmpl and _is_gemma_family(name):
        try:
            return enc_tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return enc_tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if tmpl:
        return enc_tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return user_content


def generate_answer(model, tokenizer, prompt: str, max_new_tokens: int) -> Tuple[str, float]:
    enc_tok = _text_tokenizer(tokenizer)
    formatted = _format_for_model(tokenizer, prompt)
    inputs = enc_tok(formatted, return_tensors="pt", truncation=True, max_length=MAX_SEQ_LEN)
    input_len = int(inputs["input_ids"].shape[-1])
    dev = getattr(model, "device", None) or next(model.parameters()).device
    inputs = {k: v.to(dev) for k, v in inputs.items()}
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
    text = enc_tok.decode(outputs[0][input_len:], skip_special_tokens=True).strip()
    return text, latency


def _normalize_prediction(pred: str, gold: str, *, kind: str) -> str:
    gold_s = (gold or "").strip()
    if kind == "pubmedqa":
        return _normalize_pubmed_label(pred)
    if kind == "faq":
        # Token overlap F1-ish binary: accept if ≥40% of gold tokens appear in pred
        g_toks = [t for t in re.findall(r"[a-z0-9]+", gold_s.lower()) if len(t) > 2]
        p_toks = set(re.findall(r"[a-z0-9]+", (pred or "").lower()))
        if not g_toks:
            return ""
        hit = sum(1 for t in g_toks if t in p_toks) / len(g_toks)
        return "match" if hit >= 0.4 else "miss"
    # MCQ
    letters = "".join(chr(ord("A") + i) for i in range(5))
    gold_u = gold_s.upper()[:1]
    if gold_u in letters:
        m = re.search(rf"\b([{letters}])\b", (pred or "").upper())
        return m.group(1) if m else ""
    return (pred or "").strip()


def calculate_accuracy(predictions: List[str], gold_labels: List[str], kinds: List[str]) -> float:
    correct = 0
    for pred, gold, kind in zip(predictions, gold_labels, kinds):
        pn = _normalize_prediction(pred, gold, kind=kind)
        if kind == "faq":
            correct += int(pn == "match")
        elif kind == "pubmedqa":
            correct += int(pn == _normalize_pubmed_label(gold))
        else:
            correct += int(pn == (gold or "").strip().upper()[:1])
    return correct / len(predictions) if predictions else 0.0


def _safe_cuda_gc() -> None:
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


# ─── One model ────────────────────────────────────────────────────────────────
def run_one_model(
    model_meta: Dict[str, str],
    *,
    max_items: int = 100,
    datasets: Optional[Sequence[str]] = None,
    force: bool = False,
    rag_ready: Optional[bool] = None,
) -> Dict[str, Any]:
    short = model_meta["short"]
    model_id = _resolve_model_id(model_meta["id"])
    ds_list = list(datasets or DATASET_NAMES)
    out_dir = Path(OUTPUT_DIR) / short
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / f"{short}_summary.json"
    if summary_path.is_file() and not force:
        try:
            with open(summary_path, encoding="utf-8") as f:
                prev = json.load(f)
            if isinstance(prev, dict) and prev.get("status") == "ok":
                print(f"SKIP {short} (ok summary exists). Use force=True to redo.")
                return prev
        except Exception:
            pass

    print(f"\n{'=' * 80}\nModel: {short} | {model_id}\n{'=' * 80}")
    _hf_token()
    _safe_cuda_gc()

    try:
        load_id = _resolve_model_id(model_meta["id"])
        print(f"Loading via {QUANT_BACKEND}: {load_id}")
        model, tokenizer, backend = _load_model_and_tokenizer(load_id)
        enc = _text_tokenizer(tokenizer)
        if getattr(enc, "pad_token_id", None) is None and getattr(enc, "eos_token_id", None) is not None:
            enc.pad_token = enc.eos_token
        print(f"Loaded OK ({backend})")
        generate_answer(model, tokenizer, "Reply with only the single letter: A", 4)
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        print(f"FAILED to load {short}: {err}")
        fail = {
            "status": "failed",
            "model": short,
            "model_id": model_id,
            "error": err,
            "stage": "load",
        }
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(fail, f, indent=2)
        return fail

    global _rag_init_done
    if rag_ready is None:
        _rag_init_done = False
        rag_ok = _init_rag() if USE_RAG else False
    else:
        rag_ok = bool(rag_ready)

    if USE_RAG and REQUIRE_RAG and not rag_ok:
        err = "RAG required but index not found — attach updated rag-index (T1)"
        print(f"Abort {short}: {err}")
        diagnose_rag()
        del model, tokenizer
        _safe_cuda_gc()
        fail = {
            "status": "failed",
            "model": short,
            "model_id": model_id,
            "error": err,
            "stage": "rag",
        }
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(fail, f, indent=2)
        return fail

    if not rag_ok:
        print(f"WARNING {short}: RAG unavailable — running NoRAG only")

    results: Dict[str, Any] = {
        "status": "ok",
        "model": short,
        "model_id": model_id,
        "max_items": max_items,
        "quant_backend": QUANT_BACKEND,
        "rag_ok": rag_ok,
    }
    answer_rows: List[Dict[str, Any]] = []

    for dataset_name in ds_list:
        items, labels = load_dataset_items(dataset_name, max_items)
        if not items:
            print(f"   Skip empty dataset {dataset_name}")
            results[f"{dataset_name}_error"] = "empty_or_unavailable"
            continue
        kinds = [
            ("pubmedqa" if dataset_name == "pubmedqa" else ("faq" if dataset_name == "medquad" else "mcq"))
            for _ in items
        ]
        gen_tokens = (
            PUBMEDQA_MAX_NEW_TOKENS
            if dataset_name == "pubmedqa"
            else (MEDQUAD_MAX_NEW_TOKENS if dataset_name == "medquad" else MCQ_MAX_NEW_TOKENS)
        )
        # RAG configs only when index is ready
        if rag_ok and dataset_name in RAG_DATASETS:
            configs = ["norag", "rag"]
        else:
            configs = ["norag"]
        for config in configs:
            csv_path = out_dir / f"{short}_{dataset_name}_{config}_answers.csv"
            if csv_path.is_file() and not force:
                print(f"   SKIP {csv_path.name}")
                continue
            print(f"\n   {dataset_name.upper()} · {config.upper()} · n={len(items)}")
            predictions: List[str] = []
            latencies: List[float] = []
            rows_cfg: List[Dict[str, Any]] = []
            t0 = time.time()
            for i, item in enumerate(items, start=1):
                rag_ctx = get_rag_context(item["question"], dataset_name) if config == "rag" else None
                prompt = build_prompt(
                    item, dataset_name, use_rag=(config == "rag"), rag_context=rag_ctx
                )
                gold = labels[i - 1]
                try:
                    pred_text, gen_time = generate_answer(model, tokenizer, prompt, gen_tokens)
                except Exception as exc:
                    print(f"      Error item {i}: {exc}")
                    pred_text, gen_time = "", 0.0
                predictions.append(pred_text)
                latencies.append(gen_time)
                kind = kinds[i - 1]
                pn = _normalize_prediction(pred_text, gold, kind=kind)
                if kind == "faq":
                    ok = int(pn == "match")
                elif kind == "pubmedqa":
                    ok = int(pn == _normalize_pubmed_label(gold))
                else:
                    ok = int(pn == (gold or "").strip().upper()[:1])
                row = {
                    "dataset": dataset_name,
                    "config": config,
                    "item_index": i,
                    "id": item.get("id", ""),
                    "question": item.get("question", ""),
                    "gold": gold,
                    "prediction": pred_text,
                    "prediction_norm": pn,
                    "correct": ok,
                    "latency_s": round(gen_time, 4),
                    "used_rag": int(bool(rag_ctx)),
                }
                rows_cfg.append(row)
                answer_rows.append(row)
                if i == 1 or i % 25 == 0 or i == len(items):
                    print(f"      {i}/{len(items)} | last={gen_time:.2f}s")

            acc = calculate_accuracy(predictions, labels, kinds)
            mean_lat = sum(latencies) / len(latencies) if latencies else 0.0
            key = f"{dataset_name}_{config}"
            results[key] = {
                "n_items": len(items),
                "accuracy": round(acc, 4),
                "mean_latency_s": round(mean_lat, 4),
                "total_time_s": round(time.time() - t0, 2),
            }
            print(f"   {key}: acc={acc:.2%} | {mean_lat:.3f}s/q")
            if rows_cfg:
                with open(csv_path, "w", encoding="utf-8", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows_cfg[0].keys()))
                    w.writeheader()
                    w.writerows(rows_cfg)

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    all_csv = out_dir / f"{short}_all_answers.csv"
    if answer_rows:
        with open(all_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(answer_rows[0].keys()))
            w.writeheader()
            w.writerows(answer_rows)
    print(f"Saved {summary_path}")

    del model, tokenizer
    _safe_cuda_gc()
    return results


def run_all(
    models: str = "12-15",
    *,
    max_items: int = 100,
    smoke: bool = False,
    datasets: Optional[str] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """
    models: short name, comma-list, 'all', '12-15', 'biomistral', '6-15', or 'remaining'
    datasets: comma-list or None (= all 7)
    smoke: if True, max_items=10
    """
    if smoke:
        max_items = 10
    _hf_token()
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    models_key = (models or "12-15").strip().lower()
    ranged = _select_models_by_range(models_key)
    if ranged is not None:
        selected = ranged
    elif models_key in ("all", "research15", "15", "research"):
        selected = list(RESEARCH_15_MODELS)
    else:
        wanted = {x.strip() for x in models.split(",") if x.strip()}
        selected = [m for m in RESEARCH_15_MODELS if m["short"] in wanted or m["id"] in wanted]
        if not selected and wanted <= {"llm", "slm"}:
            selected = [m for m in RESEARCH_15_MODELS if m["family"] in wanted]
        if not selected:
            raise ValueError(
                f"Unknown models {wanted}. Use short names, 'all', '12-15', 'biomistral', "
                f"'6-15', or 'remaining'. Short names: {[m['short'] for m in RESEARCH_15_MODELS]}"
            )

    print(
        f"Selected {len(selected)} models: {[m['short'] for m in selected]}",
        flush=True,
    )

    if datasets:
        ds_list = [x.strip() for x in datasets.split(",") if x.strip()]
    else:
        ds_list = list(DATASET_NAMES)

    # One-time RAG preflight (do not abort whole campaign if missing)
    global _rag_init_done
    _rag_init_done = False
    rag_ok = False
    if USE_RAG:
        print("\n=== RAG preflight ===")
        diagnose_rag()
        rag_ok = _init_rag()
        if not rag_ok:
            print(
                "WARNING: RAG index not found. Attach updated rag-index (T1) under Add Data.\n"
                "Continuing with NoRAG-only (set REQUIRE_RAG=1 to hard-fail)."
            )
        else:
            print("RAG ready for NoRAG + Retrieval arms.")

    print(
        f"Campaign: {len(selected)} models × {len(ds_list)} datasets × "
        f"{'NoRAG+RAG' if rag_ok else 'NoRAG-only'} × n={max_items}\n"
        f"Output: {OUTPUT_DIR} | RAG variant: {RAG_PRIMARY_VARIANT} | rag_ok={rag_ok}"
    )

    summaries: Dict[str, Any] = {}
    n_ok = n_fail = 0
    for meta in selected:
        res = run_one_model(
            meta,
            max_items=max_items,
            datasets=ds_list,
            force=force,
            rag_ready=rag_ok,
        )
        summaries[meta["short"]] = res
        if isinstance(res, dict) and res.get("status") == "ok":
            n_ok += 1
        else:
            n_fail += 1
        # Persist campaign summary after each model (resume-friendly)
        out = Path(OUTPUT_DIR) / "campaign_summary.json"
        with open(out, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "n_ok": n_ok,
                    "n_failed": n_fail,
                    "rag_ok": rag_ok,
                    "max_items": max_items,
                    "models": summaries,
                },
                f,
                indent=2,
                default=str,
            )

    out = Path(OUTPUT_DIR) / "campaign_summary.json"
    print(f"\nDone. ok={n_ok} failed={n_fail} | {out}")
    if n_ok == 0:
        print(
            "ALL MODELS FAILED. Typical causes:\n"
            "  1) HF_TOKEN secret missing / gated model access\n"
            "  2) RAG missing and REQUIRE_RAG=1\n"
            "  3) OOM / CUDA — Restart Session and run one model first:\n"
            "       os.environ['GP_MODELS']='MediPhi'\n"
            "  Check each folder under /kaggle/working/n100_t1_15x7/<Model>/ *_summary.json"
        )
    return summaries


def _is_jupyter_kernel_launch() -> bool:
    av = list(sys.argv)
    if any(a == "-f" for a in av[1:]):
        return True
    if len(av) >= 3 and str(av[2]).endswith(".json"):
        return True
    launcher = Path(str(av[0])).name.lower() if av else ""
    if "kernel_launcher" in launcher or "ipykernel" in launcher:
        return True
    # Kaggle / Colab notebooks
    if os.path.isdir("/kaggle") or "google.colab" in sys.modules:
        return True
    return False


if __name__ == "__main__":
    # Default: models 12–15 (BioMistral7B → Med42)
    # Aliases: GP_MODELS=biomistral | 12-15 | all
    smoke = os.environ.get("GP_SMOKE", "0").strip().lower() in ("1", "true", "yes")
    models = (os.environ.get("GP_MODELS") or "12-15").strip()
    max_items = int(os.environ.get("GP_MAX_ITEMS") or "100")
    force = os.environ.get("GP_FORCE", "0").strip().lower() in ("1", "true", "yes")
    print(
        f"Starting run_all(models={models!r}, max_items={max_items}, smoke={smoke}, force={force})",
        flush=True,
    )
    run_all(models=models, max_items=max_items, smoke=smoke, force=force)
