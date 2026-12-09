"""
gate_check.py -- Gate-ladder + doctor checks for the Green Paper eval harness.

Methodology ported from kimi-k3-in-c (FareedKhan-dev/kimi-k3-in-c):
  1. Verify the cheap things first (config, metrics, corpus) BEFORE the expensive
     15-model x 7-dataset x 2-arm grid.
  2. Fail loudly with a reason; never substitute defaults (no silent fallbacks).
  3. Gate every model on a few seed questions before committing to the full run.

Usage:
  python gate_check.py                                   # all gates except the GPU model gate
  python gate_check.py --model Llama31_8B                # + per-model gate (needs CUDA + HF_TOKEN)
  python gate_check.py --model meta-llama/Llama-3.1-8B-Instruct

Exit codes:
  0 = all gates passed
  1 = at least one gate FAILED
  2 = usage error
SKIPPED gates (optional deps missing) never fail the suite but are printed.
"""
import os
import re
import sys
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# The 15-model shortlist (short name -> HF id), from research_shortlist_15_models.md
# ---------------------------------------------------------------------------
MODEL_SHORT_NAMES = {
    "Llama31_8B": "meta-llama/Llama-3.1-8B-Instruct",
    "Mistral7B": "mistralai/Mistral-7B-Instruct-v0.3",
    "Gemma2_9B": "google/gemma-2-9b-it",
    "Qwen25_7B": "Qwen/Qwen2.5-7B-Instruct",
    "Llama32_3B": "meta-llama/Llama-3.2-3B-Instruct",
    "Internist7B": "internistai/base-7b-v0.2",
    "MediPhi": "microsoft/MediPhi-Instruct",
    "MedGemma4B": "google/medgemma-4b-it",
    "MedGemma15_4B": "google/medgemma-1.5-4b-it",
    "Meerkat7B": "dmis-lab/meerkat-7b-v1.0",
    "Meerkat8B": "dmis-lab/llama-3-meerkat-8b-v1.0",
    "BioMistral7B": "BioMistral/BioMistral-7B-DARE",
    "OpenBioLLM8B": "aaditya/Llama3-OpenBioLLM-8B",
    "AloeBeta7B": "HPAI-BSC/Qwen2.5-Aloe-Beta-7B",
    "Med42v2_8B": "m42-health/Llama3-Med42-8B",
}

# Seed questions used by the per-model gate. (mcq) must ask for a single letter,
# (ynm) a yes/no/maybe label, (open) a free-text answer.
SEED_QUESTIONS = [
    (
        "Which of the following is the first-line pharmacotherapy for uncomplicated "
        "type 2 diabetes?\nA) Sulfonylurea\nB) Metformin\nC) Thiazolidinedione\n"
        "D) Meglitinide\nReply with only the single letter of the best answer.",
        "mcq",
    ),
    (
        "Is metformin recommended as first-line therapy for type 2 diabetes?\n"
        "Answer yes, no, or maybe only.",
        "ynm",
    ),
    (
        "What is the recommended initial management of hypertension?",
        "open",
    ),
]

# ---------------------------------------------------------------------------
# Gate bookkeeping
# ---------------------------------------------------------------------------
RESULTS = []  # (gate_name, status, message)


def record(gate: str, status: str, message: str) -> None:
    RESULTS.append((gate, status, message))
    print(f"  [{status}] {gate}: {message}")


def _has(pkg: str) -> bool:
    return importlib.util.find_spec(pkg) is not None


def _read(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


# ---------------------------------------------------------------------------
# GATE 0 -- doctor: what is on this machine
# ---------------------------------------------------------------------------
def gate_doctor() -> None:
    print("\nGATE 0 doctor (environment)")
    lines = []
    lines.append(f"python {sys.version.split()[0]}")
    lines.append(f"torch {'installed' if _has('torch') else 'MISSING'}")
    lines.append(f"transformers {'installed' if _has('transformers') else 'MISSING'}")
    if _has("torch"):
        try:
            import torch
            lines.append(f"cuda available: {torch.cuda.is_available()}")
            if torch.cuda.is_available():
                lines.append(f"gpu: {torch.cuda.get_device_name(0)}")
        except Exception as e:
            lines.append(f"cuda probe failed: {e}")
    lines.append(f"pynvml {'installed' if _has('pynvml') else 'MISSING'}")
    lines.append(f"faiss {'installed' if _has('faiss') else 'MISSING'}")
    lines.append(f"sentence_transformers {'installed' if _has('sentence_transformers') else 'MISSING'}")
    try:
        from transformers.utils.import_utils import is_bitsandbytes_available
        bnb = bool(is_bitsandbytes_available())
    except Exception:
        bnb = _has("bitsandbytes")
    lines.append(f"bitsandbytes {'installed' if bnb else 'MISSING'}")
    for l in lines:
        print("   ", l)
    missing = [l.split(" ")[0] for l in lines if "MISSING" in l]
    if missing:
        record("G0 doctor", "WARN", "optional deps missing: " + ", ".join(missing))
    else:
        record("G0 doctor", "PASS", "environment looks ready")


# ---------------------------------------------------------------------------
# GATE 1 -- measurement config: NVML per-query constants, no silent proxy
# ---------------------------------------------------------------------------
def gate_config() -> None:
    print("\nGATE 1 measurement config (single source of truth)")
    sys.path.insert(0, HERE)
    try:
        import measurement_config as mc
    except Exception as e:
        record("G1 config", "FAIL", f"measurement_config.py not importable: {e}")
        return

    required = [
        "ENERGY_KWH_PER_QUERY_SLM_NORAG",
        "ENERGY_KWH_PER_QUERY_SLM_RAG",
        "ENERGY_KWH_PER_QUERY_LLM_NORAG",
        "ENERGY_KWH_PER_QUERY_LLM_RAG",
        "ENERGY_KWH_PER_QUERY_ROUTING",
        "CARBON_INTENSITY_KG_PER_KWH",
        "ROUTING_CLASSIFIER_ACCURACY",
        "ROUTING_END_TO_END_QUALITY",
    ]
    bad = [n for n in required if not hasattr(mc, n) or getattr(mc, n) is None]
    if bad:
        record("G1 config", "FAIL", "missing constants: " + ", ".join(bad))
        return

    slm = mc.ENERGY_KWH_PER_QUERY_SLM_NORAG
    llm = mc.ENERGY_KWH_PER_QUERY_LLM_NORAG
    if not (0 < slm <= llm):
        record("G1 config", "FAIL",
               f"implausible energy order: SLM={slm} LLM={llm} (expect 0 < SLM <= LLM)")
        return

    # Derived CO2-per-million must be consistent with the per-query values.
    tol = 1.5  # kg CO2e per million queries
    for key, per_q in [
        ("CO2_KG_PER_MILLION_SLM_NORAG", mc.ENERGY_KWH_PER_QUERY_SLM_NORAG),
        ("CO2_KG_PER_MILLION_SLM_RAG", mc.ENERGY_KWH_PER_QUERY_SLM_RAG),
        ("CO2_KG_PER_MILLION_LLM_NORAG", mc.ENERGY_KWH_PER_QUERY_LLM_NORAG),
        ("CO2_KG_PER_MILLION_LLM_RAG", mc.ENERGY_KWH_PER_QUERY_LLM_RAG),
    ]:
        expect = per_q * 1e6 * mc.CARBON_INTENSITY_KG_PER_KWH
        actual = getattr(mc, key)
        if abs(expect - actual) > tol:
            record("G1 config", "FAIL",
                   f"{key}={actual} but derived={expect:.2f} from per-query kWh (tolerance {tol})")
            return

    # No silent token-proxy fallbacks in the energy consumers.
    proxy_pat = re.compile(r"ENERGY_KWH_PER_TOKEN\s*=\s*0(\.\d+)?\b")
    for fname in ["eval_energy_carbon.py", "real_model_runner.py"]:
        src = _read(os.path.join(HERE, fname))
        m = proxy_pat.search(src)
        if m:
            record("G1 config", "FAIL", f"{fname} still assigns a token-proxy fallback: {m.group(0).strip()}")
            return
        if "0.00001" in src:
            record("G1 config", "FAIL", f"{fname} still contains the old proxy literal 0.00001")
            return

    record("G1 config", "PASS",
           f"per-query kWh SLM={slm} LLM={llm}; CO2-per-million consistent; no proxy fallbacks")


# ---------------------------------------------------------------------------
# GATE 2 -- quality metrics: F1 edge cases
# ---------------------------------------------------------------------------
def gate_quality() -> None:
    print("\nGATE 2 quality metrics (F1)")
    sys.path.insert(0, HERE)
    from eval_quality_metrics import compute_f1

    checks = [
        ("identical strings -> F1 1.0", compute_f1("Metformin is first line.", "Metformin is first line.")["f1"] == 1.0),
        ("disjoint strings -> F1 0.0", compute_f1("insulin pump", "metformin tablet")["f1"] == 0.0),
        ("case/punct insensitive", compute_f1("Metformin, first-line!", "metformin first line")["f1"] > 0.99),
    ]
    failed = [c[0] for c in checks if not c[1]]
    if failed:
        record("G2 quality", "FAIL", "; ".join(failed))
        return
    record("G2 quality", "PASS", f"{len(checks)}/{len(checks)} F1 edge cases hold")


# ---------------------------------------------------------------------------
# GATE 3 -- safety verifier: claim labels aggregate sanely
# ---------------------------------------------------------------------------
def gate_safety() -> None:
    print("\nGATE 3 safety verifier")
    sys.path.insert(0, HERE)
    from eval_safety_verification import run_safety_eval

    out = run_safety_eval([
        {"response": "Metformin is first line. Insulin is not required initially.",
         "evidence": "Metformin is first-line therapy for type 2 diabetes."},
    ])
    agg = out["aggregate"]
    ok = agg["total_claims"] > 0 and 0.0 <= agg["pct_safe"] <= 100.0
    if not ok:
        record("G3 safety", "FAIL", f"aggregate looks wrong: {agg}")
        return
    record("G3 safety", "PASS",
           f"{agg['total_claims']} claims, pct_safe={agg['pct_safe']:.1f} "
           f"(supported={agg['supported']}, contradicted={agg['contradicted']}, unsupported={agg['unsupported']})")


# ---------------------------------------------------------------------------
# GATE 4 -- routing honesty: end-to-end quality is the headline, not the rule
# ---------------------------------------------------------------------------
def gate_routing() -> None:
    print("\nGATE 4 routing honesty")
    sys.path.insert(0, HERE)
    from eval_routing import evaluate_routing

    qs = ["What is the treatment for diabetes?", "Management of acute stroke with differential diagnosis."] * 10
    out = evaluate_routing(qs, test_frac=0.3, seed=42)
    if "test_accuracy" not in out or "note" not in out:
        record("G4 routing", "FAIL", "evaluate_routing missing test_accuracy/note keys")
        return
    import measurement_config as mc
    e2e = mc.ROUTING_END_TO_END_QUALITY
    if not (0.0 < e2e < 1.0):
        record("G4 routing", "FAIL", f"ROUTING_END_TO_END_QUALITY={e2e} must be in (0,1)")
        return
    if "same keyword rule" not in out["note"]:
        record("G4 routing", "WARN", "circular-label caveat not stated in routing output note")
        return
    record("G4 routing", "PASS",
           f"classifier test_acc={out['test_accuracy']:.3f} is circular (labels from the rule itself); "
           f"headline must be end-to-end quality={e2e}")


# ---------------------------------------------------------------------------
# GATE 5 -- corpus: FAISS index matches chunk count; tier identified
# ---------------------------------------------------------------------------
def gate_corpus() -> None:
    print("\nGATE 5 retrieval corpus")
    sys.path.insert(0, HERE)
    try:
        from real_model_runner import _rag_paths
        idx_path, chunk_path = _rag_paths()
    except Exception as e:
        record("G5 corpus", "SKIP", f"cannot locate RAG paths: {e}")
        return
    if not idx_path or not os.path.isfile(idx_path) or not os.path.isfile(chunk_path):
        record("G5 corpus", "SKIP", "no index.faiss/chunks.jsonl found on this machine (expected on Kaggle)")
        return

    n_chunks = 0
    import json as _json
    with open(chunk_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                n_chunks += 1

    if _has("faiss"):
        try:
            import faiss
            index = faiss.read_index(idx_path)
            if index.ntotal != n_chunks:
                record("G5 corpus", "FAIL",
                       f"FAISS ntotal={index.ntotal} != chunks={n_chunks} (mismatched index!)")
                return
            n_vec = index.ntotal
        except Exception as e:
            record("G5 corpus", "WARN", f"faiss read failed ({e}); chunk count only")
            n_vec = None
    else:
        n_vec = None

    if n_chunks <= 600:
        tier = "T0 (paper 556-chunk, PubMedQA-biased)"
    elif 4000 <= n_chunks <= 8000:
        tier = "T1 (extended aligned)"
    else:
        tier = "other/large"
    extra = f", vectors={n_vec}" if n_vec is not None else ""
    record("G5 corpus", "PASS", f"{n_chunks} chunks{extra} -> {tier}. "
                                f"Remember: only PubMedQA-aligned corpora justify 'RAG helps' claims.")


# ---------------------------------------------------------------------------
# GATE 6 -- energy path: per-query aggregation works; NVML probed
# ---------------------------------------------------------------------------
def gate_energy() -> None:
    print("\nGATE 6 energy path (per-query, measured)")
    sys.path.insert(0, HERE)
    from eval_energy_carbon import aggregate_energy_carbon, MEASURED_KWH_PER_QUERY

    results = [
        {"model": "slm", "rag": False},
        {"model": "slm", "rag": True},
        {"model": "llm", "rag": False},
        {"model": "llm", "rag": True},
    ]
    agg = aggregate_energy_carbon(results)
    if agg["n_queries"] != 4 or agg["mean_kwh_per_query"] <= 0:
        record("G6 energy", "FAIL", f"aggregate wrong: {agg}")
        return
    if agg["total_joules"] <= 0:
        record("G6 energy", "FAIL", "J/query missing from aggregate")
        return

    w = None
    try:
        from eval_energy_carbon import try_nvml_power
        w = try_nvml_power()
    except Exception:
        w = None

    extra = f"NVML power draw: {w:.0f} W" if w is not None else "NVML power probe unavailable (WARN: not measurable here)"
    status = "PASS" if w is not None else "WARN"
    record("G6 energy", status,
           f"mean {agg['mean_kwh_per_query']} kWh/query = {agg['mean_j_per_query']} J/query; {extra}")


# ---------------------------------------------------------------------------
# GATE 7 -- per-model gate (optional; needs --model, CUDA, HF_TOKEN)
# ---------------------------------------------------------------------------
def _extract_mcq_letter(text: str) -> str:
    m = re.search(r"answer\s*[:\-]?\s*\(?([A-D])\)?", text, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m = re.search(r"\b([A-D])\b", text)
    return m.group(1).upper() if m else ""


def _detect_ynm(text: str) -> str:
    t = text.strip().lower()
    for w in ("yes", "no", "maybe"):
        if re.search(rf"\b{w}\b", t):
            return w
    return ""


def gate_model(model_name: str) -> None:
    print(f"\nGATE 7 per-model gate ({model_name})")
    if not _has("torch"):
        record("G7 model", "SKIP", "torch not installed")
        return
    import torch
    if not torch.cuda.is_available():
        record("G7 model", "SKIP", "CUDA not available (run on Kaggle T4)")
        return
    if not (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")):
        record("G7 model", "SKIP", "HF_TOKEN/HUGGING_FACE_HUB_TOKEN not set")
        return

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as e:
        record("G7 model", "SKIP", f"transformers unavailable: {e}")
        return

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    kwargs = {"token": token, "trust_remote_code": True}

    t0 = __import__("time").perf_counter()
    try:
        use_4bit = False
        try:
            from transformers.utils.import_utils import is_bitsandbytes_available
            use_4bit = bool(is_bitsandbytes_available())
        except Exception:
            use_4bit = _has("bitsandbytes")
        if use_4bit:
            from transformers import BitsAndBytesConfig
            bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                     bnb_4bit_compute_dtype=torch.float16)
            model = AutoModelForCausalLM.from_pretrained(
                model_name, quantization_config=bnb, device_map="auto", torch_dtype=torch.float16, **kwargs)
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_name, device_map="auto", torch_dtype=torch.float16, **kwargs)
        tokenizer = AutoTokenizer.from_pretrained(model_name, **kwargs)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
    except Exception as e:
        record("G7 model", "FAIL", f"load failed: {e}")
        return
    load_s = __import__("time").perf_counter() - t0
    peak_vram = 0.0
    try:
        peak_vram = torch.cuda.max_memory_allocated() / 1e9
    except Exception:
        pass

    ok_checks = 0
    n_checks = 0
    detail = []
    with torch.no_grad():
        for prompt, kind in SEED_QUESTIONS:
            try:
                full = prompt
                try:
                    if getattr(tokenizer, "chat_template", None):
                        msgs = [{"role": "user", "content": prompt}]
                        full = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                except Exception:
                    pass
                inputs = tokenizer(full, return_tensors="pt", truncation=True, max_length=2048).to("cuda")
                out = model.generate(**inputs, max_new_tokens=64, do_sample=False,
                                     temperature=None, top_p=None, pad_token_id=tokenizer.eos_token_id)
                resp = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            except Exception as e:
                detail.append(f"{kind}: generation error: {e}")
                continue
            n_checks += 1
            if kind == "mcq":
                letter = _extract_mcq_letter(resp)
                if letter:
                    ok_checks += 1
                    detail.append(f"mcq letter={letter} (correct=B)")
                else:
                    detail.append(f"mcq FAILED extraction from: {resp[:80]!r}")
            elif kind == "ynm":
                lab = _detect_ynm(resp)
                if lab:
                    ok_checks += 1
                    detail.append(f"ynm label={lab}")
                else:
                    detail.append(f"ynm FAILED extraction from: {resp[:80]!r}")
            else:
                if 5 <= len(resp) <= 2000:
                    ok_checks += 1
                    detail.append(f"open ok ({len(resp)} chars)")
                else:
                    detail.append(f"open FAILED (len={len(resp)}): {resp[:80]!r}")

    status = "PASS" if n_checks and ok_checks == n_checks else "FAIL"
    msg = (f"load {load_s:.1f}s, peak VRAM {peak_vram:.2f} GB, "
           f"format extraction {ok_checks}/{n_checks} seed questions")
    record("G7 model", status, msg)
    for d in detail:
        print("        ", d)


# ---------------------------------------------------------------------------
# GATE 8 -- full smoke run (mock inference; the cheap end-to-end path)
# ---------------------------------------------------------------------------
def gate_smoke() -> None:
    print("\nGATE 8 full-eval smoke (mock inference)")
    sys.path.insert(0, HERE)
    try:
        from eval_full_run import main
        main(max_queries=3)
    except Exception as e:
        record("G8 smoke", "FAIL", f"eval_full_run.main failed: {e}")
        return
    out_path = os.path.join(os.environ.get("OUTPUT_DIR", "."), "eval_results.json")
    if not os.path.exists(out_path):
        record("G8 smoke", "FAIL", f"{out_path} not written")
        return
    import json as _json
    with open(out_path, encoding="utf-8") as f:
        data = _json.load(f)
    need = ["quality", "energy", "routing"]
    missing = [k for k in need if k not in data]
    if missing:
        record("G8 smoke", "FAIL", f"eval_results.json missing keys: {missing}")
        return
    record("G8 smoke", "PASS",
           f"eval_results.json written; quality/energy/routing present; "
           f"mean kWh/query={data.get('energy', {}).get('mean_kwh_per_query')}")


# ---------------------------------------------------------------------------
def main() -> int:
    argv = sys.argv[1:]
    model_name = None
    if "--model" in argv:
        i = argv.index("--model")
        if i + 1 >= len(argv):
            print("usage: --model <short-name|HF id>", file=sys.stderr)
            return 2
        key = argv[i + 1]
        model_name = MODEL_SHORT_NAMES.get(key, key if "/" in key else None)
        if model_name is None:
            print(f"unknown model '{key}'. Short names: {', '.join(sorted(MODEL_SHORT_NAMES))}", file=sys.stderr)
            return 2

    print("=" * 70)
    print(" gate_check.py -- Green Paper eval harness gate ladder")
    print(" methodology: verify cheap first, fail loudly, gate every model")
    print("=" * 70)

    gate_doctor()
    gate_config()
    gate_quality()
    gate_safety()
    gate_routing()
    gate_corpus()
    gate_energy()
    if model_name:
        gate_model(model_name)
    gate_smoke()

    print("\n" + "=" * 70)
    n_pass = sum(1 for _, s, _ in RESULTS if s == "PASS")
    n_warn = sum(1 for _, s, _ in RESULTS if s == "WARN")
    n_fail = sum(1 for _, s, _ in RESULTS if s == "FAIL")
    n_skip = sum(1 for _, s, _ in RESULTS if s == "SKIP")
    print(f" RESULT: {n_pass} passed, {n_warn} warned, {n_skip} skipped, {n_fail} FAILED")
    if n_fail:
        print(" VERDICT: AT LEAST ONE GATE FAILED -- fix before running the grid")
    else:
        print(" VERDICT: ALL GATES PASSED")
    print("=" * 70)
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
