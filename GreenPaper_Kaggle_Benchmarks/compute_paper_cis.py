#!/usr/bin/env python3
"""Compute Wilson / bootstrap CIs for the five ACL paper models.

Primary source for paper-matched accuracies: ../finding/*_results.json
(The combined predictions CSV does not contain these five model IDs.)

Usage:
  python compute_paper_cis.py
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent
FINDING = ROOT.parent / "finding"
COMBINED_CSV = ROOT / "result" / "benchmark_results_all_predictions_combined.csv"
OUT_CSV = ROOT / "result" / "paper_accuracy_cis.csv"
OUT_MD = ROOT / "result" / "paper_accuracy_cis.md"

PAPER_TARGETS = {
    "Llama 3.1 8B": {
        "file": "meta-llama_Llama-3.1-8B-Instruct_results.json",
        "family": "general",
        "medqa": 59.0,
        "pqa_nr": 75.0,
        "pqa_r": 77.0,
        "mmlu": 63.7,
    },
    "Mistral 7B": {
        "file": "mistralai_Mistral-7B-Instruct-v0.3_results.json",
        "family": "general",
        "medqa": 49.4,
        "pqa_nr": 48.5,
        "pqa_r": 67.5,
        "mmlu": 58.6,
    },
    "Internist 7B": {
        "file": "internistai_base-7b-v0.2_results.json",
        "family": "medical",
        "medqa": 55.7,
        "pqa_nr": 66.5,
        "pqa_r": 68.0,
        "mmlu": 66.1,
    },
    "MediPhi": {
        "file": "microsoft_MediPhi-Instruct_results.json",
        "family": "medical",
        "medqa": 51.8,
        "pqa_nr": 63.5,
        "pqa_r": 73.5,
        "mmlu": 72.4,
    },
    "MedGemma 4B": {
        "file": "google_medgemma-4b-it_results.json",
        "family": "medical",
        "medqa": 50.0,
        "pqa_nr": 72.5,
        "pqa_r": 79.0,
        "mmlu": 61.9,
    },
}

Z95 = 1.959963984540054
RNG_SEED = 20260304


def wilson_ci(k: int, n: int, z: float = Z95) -> Tuple[float, float, float]:
    if n <= 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / den
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / den
    return p, max(0.0, center - half), min(1.0, center + half)


def bootstrap_delta_pp(
    k_nr: int,
    n_nr: int,
    k_r: int,
    n_r: int,
    n_boot: int = 10000,
    seed: int = RNG_SEED,
) -> Tuple[float, float, float]:
    """Unpaired binomial bootstrap for Retrieval-NoRetrieval delta in percentage points.

    Item-level paired vectors are unavailable for the paper runs, so McNemar is
    not computed. This CI is wider than a paired bootstrap would be.
    """
    import random

    if n_nr <= 0 or n_r <= 0:
        return float("nan"), float("nan"), float("nan")
    delta = 100.0 * (k_r / n_r - k_nr / n_nr)
    rng = random.Random(seed)
    samples: List[float] = []
    for _ in range(n_boot):
        nr = sum(1 for _ in range(n_nr) if rng.random() < (k_nr / n_nr))
        rr = sum(1 for _ in range(n_r) if rng.random() < (k_r / n_r))
        samples.append(100.0 * (rr / n_r - nr / n_nr))
    samples.sort()
    lo = samples[int(0.025 * (n_boot - 1))]
    hi = samples[int(0.975 * (n_boot - 1))]
    return delta, lo, hi


def successes(acc: float, n: int) -> int:
    return int(round(acc * n))


def check_combined_csv() -> str:
    if not COMBINED_CSV.exists():
        return f"MISSING: {COMBINED_CSV}"
    needles = ("llama-3.1-8b", "mistral-7b", "internist", "mediphi", "medgemma")
    found = {n: 0 for n in needles}
    n_rows = 0
    with COMBINED_CSV.open(encoding="utf-8", errors="replace") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            n_rows += 1
            blob = " ".join(
                [
                    row.get("inference_model_id") or "",
                    row.get("slm_model_id") or "",
                    row.get("llm_model_id") or "",
                    row.get("model_name") or "",
                ]
            ).lower()
            for n in needles:
                if n in blob:
                    found[n] += 1
    hits = {k: v for k, v in found.items() if v}
    if not hits:
        return (
            f"CSV has {n_rows} rows but none of the five paper models "
            f"(Llama 3.1 8B, Mistral 7B, Internist, MediPhi, MedGemma). "
            f"Falling back to finding/*.json."
        )
    return f"CSV rows={n_rows}; paper-model hits={hits}"


def load_finding(model: str) -> Dict:
    meta = PAPER_TARGETS[model]
    path = FINDING / meta["file"]
    return json.loads(path.read_text(encoding="utf-8"))


def pct(x: float) -> str:
    return f"{100.0 * x:.1f}"


def fmt_ci(lo: float, hi: float) -> str:
    return f"[{100.0 * lo:.1f}, {100.0 * hi:.1f}]"


def main() -> int:
    csv_note = check_combined_csv()
    rows_out: List[Dict[str, object]] = []
    mismatches: List[str] = []
    pqa_deltas: List[Tuple[str, str, float, float, float]] = []

    for model, meta in PAPER_TARGETS.items():
        data = load_finding(model)
        specs = [
            ("MedQA NR", "medqa_norag", "medqa"),
            ("PubMedQA NR", "pubmedqa_norag", "pqa_nr"),
            ("PubMedQA R", "pubmedqa_rag", "pqa_r"),
            ("MMLU Med NR", "mmlu_med_norag", "mmlu"),
        ]
        got_pct: Dict[str, float] = {}
        counts: Dict[str, Tuple[int, int]] = {}
        for label, key, paper_key in specs:
            block = data[key]
            n = int(block["n_items"])
            acc = float(block["accuracy"])
            k = successes(acc, n)
            p, lo, hi = wilson_ci(k, n)
            got = round(100.0 * p, 1)
            got_pct[paper_key] = got
            counts[key] = (k, n)
            target = meta[paper_key]
            match = abs(got - target) < 0.05
            if not match:
                mismatches.append(f"{model} {label}: got {got} paper {target}")
            rows_out.append(
                {
                    "model": model,
                    "family": meta["family"],
                    "setting": label,
                    "n": n,
                    "k": k,
                    "accuracy_pct": got,
                    "paper_pct": target,
                    "match_paper": match,
                    "wilson_lo_pct": round(100.0 * lo, 1),
                    "wilson_hi_pct": round(100.0 * hi, 1),
                    "delta_pp": "",
                    "delta_boot_lo_pp": "",
                    "delta_boot_hi_pp": "",
                    "mcnemar": "unavailable_no_item_pairs",
                }
            )

        k_nr, n_nr = counts["pubmedqa_norag"]
        k_r, n_r = counts["pubmedqa_rag"]
        delta, dlo, dhi = bootstrap_delta_pp(k_nr, n_nr, k_r, n_r)
        pqa_deltas.append((model, meta["family"], delta, dlo, dhi))
        rows_out.append(
            {
                "model": model,
                "family": meta["family"],
                "setting": "PubMedQA delta R-NR",
                "n": n_nr,
                "k": "",
                "accuracy_pct": "",
                "paper_pct": round(meta["pqa_r"] - meta["pqa_nr"], 1),
                "match_paper": abs(delta - (meta["pqa_r"] - meta["pqa_nr"])) < 0.05,
                "wilson_lo_pct": "",
                "wilson_hi_pct": "",
                "delta_pp": round(delta, 1),
                "delta_boot_lo_pp": round(dlo, 1),
                "delta_boot_hi_pp": round(dhi, 1),
                "mcnemar": "unavailable_no_item_pairs",
            }
        )

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys()))
        writer.writeheader()
        writer.writerows(rows_out)

    med = [t for t in pqa_deltas if t[1] == "medical"]
    gen = [t for t in pqa_deltas if t[1] == "general"]
    mean_med = sum(t[2] for t in med) / len(med)
    mean_gen = sum(t[2] for t in gen) / len(gen)

    lines = [
        "# Paper accuracy confidence intervals",
        "",
        f"- Combined CSV check: {csv_note}",
        "- Source used: `finding/*_results.json` (matches ACL accuracy table).",
        "- Wilson 95% CI on each accuracy; PubMedQA delta uses unpaired binomial bootstrap (item-level pairs unavailable, so McNemar not reported).",
        "",
        "## PubMedQA Retrieval delta (percentage points)",
        "",
        "| Model | Family | Delta | 95% bootstrap CI |",
        "|---|---|---:|---|",
    ]
    for model, family, delta, dlo, dhi in pqa_deltas:
        lines.append(
            f"| {model} | {family} | {delta:+.1f} | [{dlo:+.1f}, {dhi:+.1f}] |"
        )
    lines.extend(
        [
            "",
            f"Mean medical delta (point estimate): {mean_med:+.1f} pp "
            f"(paper table mean across n-sweeps was +9.2; main-table mean is {mean_med:+.1f}).",
            f"Mean general delta (point estimate): {mean_gen:+.1f} pp "
            f"(paper table mean across n-sweeps was +6.7; main-table mean is {mean_gen:+.1f}).",
            "",
            "## Accuracy Wilson 95% CIs",
            "",
            "| Model | Setting | Acc % | Paper % | 95% CI |",
            "|---|---|---:|---:|---|",
        ]
    )
    for row in rows_out:
        if row["setting"] == "PubMedQA delta R-NR":
            continue
        lines.append(
            f"| {row['model']} | {row['setting']} | {row['accuracy_pct']} | "
            f"{row['paper_pct']} | [{row['wilson_lo_pct']}, {row['wilson_hi_pct']}] |"
        )
    if mismatches:
        lines.extend(["", "## Mismatches", ""] + [f"- {m}" for m in mismatches])
    else:
        lines.extend(["", "All finding.json accuracies match the paper table within 0.05 pp.", ""])

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {OUT_CSV}")
    print(f"Wrote {OUT_MD}")
    return 0 if not mismatches else 2


if __name__ == "__main__":
    raise SystemExit(main())
