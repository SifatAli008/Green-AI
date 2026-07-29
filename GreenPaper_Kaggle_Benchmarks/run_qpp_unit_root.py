"""
Quantile Phillips-Perron (QPP) style unit-root tests on ordered benchmark series.

Implements a quantile-regression AR(1) unit-root statistic in the Phillips-Perron
spirit (no Delta-y lag augmentation; Newey-West long-run variance correction),
and reports Koenker-Xiao / Hansen-style critical values via delta^2.

Also reports classical Phillips-Perron (arch) and Quantile ADF (qadf) when available.

H0: unit root (rho = 1). Reject when t-stat < critical value (more negative).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from statsmodels.regression.quantile_regression import QuantReg
from statsmodels.stats.sandwich_covariance import S_hac_simple

# Hansen (1995) CADF critical values for constant case (model 'c'), keyed by delta^2.
# Rows: delta2 in {0.0, 0.1, ..., 1.0}; cols: 1%, 5%, 10% (one-sided left-tail).
_HANSEN_C_CV = {
    0.0: (-3.43, -2.86, -2.57),
    0.1: (-3.36, -2.81, -2.53),
    0.2: (-3.30, -2.75, -2.48),
    0.3: (-3.24, -2.69, -2.43),
    0.4: (-3.17, -2.62, -2.37),
    0.5: (-3.11, -2.56, -2.31),
    0.6: (-3.04, -2.49, -2.24),
    0.7: (-2.96, -2.41, -2.17),
    0.8: (-2.87, -2.32, -2.08),
    0.9: (-2.76, -2.21, -1.97),
    1.0: (-2.58, -1.96, -1.65),
}

_HANSEN_CT_CV = {
    0.0: (-3.96, -3.41, -3.13),
    0.1: (-3.90, -3.36, -3.08),
    0.2: (-3.84, -3.30, -3.03),
    0.3: (-3.77, -3.24, -2.97),
    0.4: (-3.70, -3.18, -2.91),
    0.5: (-3.63, -3.11, -2.84),
    0.6: (-3.55, -3.03, -2.77),
    0.7: (-3.46, -2.95, -2.68),
    0.8: (-3.36, -2.85, -2.58),
    0.9: (-3.23, -2.72, -2.45),
    1.0: (-3.04, -2.53, -2.27),
}


def _interp_hansen(delta2: float, model: str = "c") -> Tuple[float, float, float]:
    table = _HANSEN_CT_CV if model == "ct" else _HANSEN_C_CV
    d = float(np.clip(delta2, 0.0, 1.0))
    keys = sorted(table.keys())
    lo = max(k for k in keys if k <= d)
    hi = min(k for k in keys if k >= d)
    if lo == hi:
        return table[lo]
    w = (d - lo) / (hi - lo)
    a, b = table[lo], table[hi]
    return tuple((1 - w) * a[i] + w * b[i] for i in range(3))  # type: ignore[return-value]


def _newey_west_lrvar(u: np.ndarray, lags: Optional[int] = None) -> float:
    u = np.asarray(u, dtype=float).ravel()
    n = len(u)
    if n < 3:
        return float(np.var(u, ddof=1)) if n > 1 else 1.0
    if lags is None:
        lags = int(max(1, round(4 * (n / 100.0) ** (2.0 / 9.0))))
    gamma0 = float(np.dot(u, u) / n)
    s = gamma0
    for j in range(1, lags + 1):
        w = 1.0 - j / (lags + 1.0)
        cov = float(np.dot(u[j:], u[:-j]) / n)
        s += 2.0 * w * cov
    return max(s, 1e-12)


def qpp_test(
    y: Sequence[float],
    tau: float = 0.5,
    model: str = "c",
    nw_lags: Optional[int] = None,
) -> Dict[str, float]:
    """
    Quantile Phillips-Perron style unit-root test at quantile tau.

    Regression (PP form, no Delta-y lags):
      level: y_t = a + b*t + rho * y_{t-1} + e_t
    Equivalent difference form used for QR stability under H0:
      Delta y_t = a + b*t + phi * y_{t-1} + e_t,  H0: phi = 0 (rho = 1)

    Statistic: PP Z_t correction of the QR t-ratio on phi.
    Critical values: Hansen (1995) CADF via estimated delta^2 (Koenker-Xiao style).
    """
    y = np.asarray(y, dtype=float).ravel()
    y = y[np.isfinite(y)]
    n = len(y)
    if n < 40:
        raise ValueError(f"Need at least 40 observations, got {n}")

    dy = np.diff(y)
    y_lag = y[:-1]
    t = np.arange(1, len(dy) + 1, dtype=float)
    if model == "ct":
        X = np.column_stack([np.ones(len(dy)), t, y_lag])
        phi_idx = 2
    elif model == "c":
        X = np.column_stack([np.ones(len(dy)), y_lag])
        phi_idx = 1
    elif model == "n":
        X = y_lag.reshape(-1, 1)
        phi_idx = 0
    else:
        raise ValueError("model must be one of: n, c, ct")

    # Quantile regression
    qr = QuantReg(dy, X)
    fit = qr.fit(q=tau, max_iter=5000)
    phi = float(fit.params[phi_idx])
    se_phi = float(fit.bse[phi_idx])
    t_raw = phi / se_phi if se_phi > 0 else float("nan")

    resid = np.asarray(fit.resid, dtype=float)
    # Indicator residuals for score process (Koenker-Xiao delta^2)
    psi = (tau - (resid < 0).astype(float))
    # Long-run variances
    lr_u = _newey_west_lrvar(resid, nw_lags)
    lr_psi = _newey_west_lrvar(psi, nw_lags)
    # Contemporaneous / long-run cross for delta
    nobs = len(resid)
    # Use HAC of stacked series for cross LR cov of (resid, psi)
    # Simple estimator: cov(u, psi) + NW cross terms
    lags = nw_lags if nw_lags is not None else int(max(1, round(4 * (nobs / 100.0) ** (2.0 / 9.0))))
    cross0 = float(np.dot(resid, psi) / nobs)
    cross = cross0
    for j in range(1, lags + 1):
        w = 1.0 - j / (lags + 1.0)
        c1 = float(np.dot(resid[j:], psi[:-j]) / nobs)
        c2 = float(np.dot(psi[j:], resid[:-j]) / nobs)
        cross += w * (c1 + c2)
    denom = math.sqrt(max(lr_u * lr_psi, 1e-18))
    delta = float(np.clip(cross / denom, -1.0, 1.0))
    delta2 = delta * delta

    # Phillips-Perron style correction of t-ratio (semi-parametric)
    # Z_t = t_raw * sqrt(s2 / lr_u) - correction term involving (lr_u - s2)
    s2 = float(np.dot(resid, resid) / nobs)
    # Denominator factor from demeaned y_lag (PP formula for Z_t)
    if model == "n":
        ybar = 0.0
    else:
        ybar = float(np.mean(y_lag))
    ss_ylag = float(np.sum((y_lag - ybar) ** 2))
    if ss_ylag <= 0:
        z_t = t_raw
    else:
        corr = 0.5 * (lr_u - s2) * math.sqrt(nobs**2 / (ss_ylag * lr_u)) / math.sqrt(lr_u / s2) if s2 > 0 else 0.0
        # Standard PP Z_t for OLS DF regression; apply analogous scale to QR t
        z_t = t_raw * math.sqrt(s2 / lr_u) - corr if lr_u > 0 and s2 > 0 else t_raw

    cv1, cv5, cv10 = _interp_hansen(delta2, model="ct" if model == "ct" else "c")
    reject_5 = bool(z_t < cv5)

    return {
        "tau": float(tau),
        "n": int(n),
        "model": model,
        "phi": phi,
        "rho": 1.0 + phi,
        "t_raw": float(t_raw),
        "z_t_qpp": float(z_t),
        "delta2": float(delta2),
        "cv_1pct": float(cv1),
        "cv_5pct": float(cv5),
        "cv_10pct": float(cv10),
        "reject_h0_5pct": reject_5,
        "s2": float(s2),
        "lrvar": float(lr_u),
        "nw_lags": float(lags),
    }


def classical_pp(y: Sequence[float], trend: str = "c") -> Dict[str, float]:
    from arch.unitroot import PhillipsPerron

    pp = PhillipsPerron(np.asarray(y, dtype=float), trend=trend, test_type="tau")
    return {
        "stat": float(pp.stat),
        "pvalue": float(pp.pvalue),
        "lags": float(pp.lags),
        "reject_h0_5pct": bool(pp.pvalue < 0.05),
    }


def qadf_if_available(y: Sequence[float], tau: float, model: str = "c") -> Optional[Dict[str, float]]:
    try:
        from qadf import qadf
        import contextlib
        import io
    except Exception:
        return None
    # qadf prints Greek letters; silence stdout to avoid Windows cp1252 crash
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            res = qadf(np.asarray(y, dtype=float), tau=tau, model=model)
    except Exception as e:
        return {"tau": float(tau), "error": str(e)}
    # Package result attributes vary; be defensive
    out: Dict[str, float] = {"tau": float(tau)}
    for key in ("statistic", "t_stat", "tn", "stat"):
        if hasattr(res, key):
            out["t_n"] = float(getattr(res, key))
            break
    if hasattr(res, "critical_values"):
        cvs = getattr(res, "critical_values")
        if isinstance(cvs, dict):
            out["cv_1pct"] = float(cvs.get("1%", cvs.get(0.01, np.nan)))
            out["cv_5pct"] = float(cvs.get("5%", cvs.get(0.05, np.nan)))
            out["cv_10pct"] = float(cvs.get("10%", cvs.get(0.10, np.nan)))
    # Some versions nest under .results
    if "t_n" not in out and hasattr(res, "results"):
        try:
            r0 = res.results if not isinstance(res.results, list) else res.results[0]
            out["t_n"] = float(getattr(r0, "statistic", getattr(r0, "t_stat", np.nan)))
        except Exception:
            pass
    # String parse fallback
    if "t_n" not in out:
        text = str(res)
        import re

        m = re.search(r"t[ₙn]\(τ\):\s*([-0-9.]+)", text)
        if m:
            out["t_n"] = float(m.group(1))
        m1 = re.search(r"1% critical value:\s*([-0-9.]+)", text)
        m5 = re.search(r"5% critical value:\s*([-0-9.]+)", text)
        m10 = re.search(r"10% critical value:\s*([-0-9.]+)", text)
        if m1:
            out["cv_1pct"] = float(m1.group(1))
        if m5:
            out["cv_5pct"] = float(m5.group(1))
        if m10:
            out["cv_10pct"] = float(m10.group(1))
    if "t_n" in out and "cv_5pct" in out:
        out["reject_h0_5pct"] = float(out["t_n"] < out["cv_5pct"])
    return out


def load_series_from_answers(
    csv_path: Path,
    value_col: str,
    dataset: Optional[str] = None,
    config: Optional[str] = None,
) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if dataset:
        df = df[df["dataset"] == dataset]
    if config:
        df = df[df["config"] == config]
    df = df.sort_values(["dataset", "config", "item_index"]).reset_index(drop=True)
    return df


def run_battery(
    series: np.ndarray,
    label: str,
    taus: Iterable[float],
    model: str = "c",
) -> Dict:
    series = np.asarray(series, dtype=float)
    series = series[np.isfinite(series)]
    row: Dict = {"label": label, "n": int(len(series)), "model": model, "qpp": [], "qadf": []}
    try:
        row["phillips_perron"] = classical_pp(series, trend="c" if model == "c" else ("ct" if model == "ct" else "n"))
    except Exception as e:
        row["phillips_perron"] = {"error": str(e)}

    for tau in taus:
        try:
            row["qpp"].append(qpp_test(series, tau=float(tau), model=model))
        except Exception as e:
            row["qpp"].append({"tau": float(tau), "error": str(e)})
        qa = qadf_if_available(series, tau=float(tau), model="c" if model != "ct" else "ct")
        if qa is not None:
            row["qadf"].append(qa)
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Quantile Phillips-Perron (QPP) unit-root tests")
    ap.add_argument(
        "--llm-csv",
        default=r"d:\Green Paper\clinical_quest_eval_out\LLM_Llama-3.1-8B_clinical_scores.csv",
    )
    ap.add_argument(
        "--slm-csv",
        default=r"d:\Green Paper\clinical_quest_eval_out\SLM_MedGemma-4B_clinical_scores.csv",
    )
    ap.add_argument(
        "--out-dir",
        default=r"d:\Green Paper\qpp_unit_root_out",
    )
    ap.add_argument("--taus", default="0.1,0.25,0.5,0.75,0.9")
    ap.add_argument("--model", default="c", choices=["n", "c", "ct"])
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    taus = [float(x) for x in args.taus.split(",")]

    value_cols = [
        "latency_s",
        "clinical_correctness",
        "clarity",
        "completeness",
        "safety",
    ]
    sources = [
        ("LLM_Llama-3.1-8B", Path(args.llm_csv)),
        ("SLM_MedGemma-4B", Path(args.slm_csv)),
    ]

    flat_rows: List[Dict] = []
    summary: Dict = {"taus": taus, "model": args.model, "series": []}

    for model_tag, path in sources:
        df = pd.read_csv(path)
        for (dataset, config), g in df.groupby(["dataset", "config"], sort=True):
            g = g.sort_values("item_index")
            for col in value_cols:
                if col not in g.columns:
                    continue
                y = g[col].to_numpy(dtype=float)
                label = f"{model_tag}|{dataset}|{config}|{col}"
                result = run_battery(y, label=label, taus=taus, model=args.model)
                summary["series"].append(result)
                for q in result["qpp"]:
                    if "error" in q:
                        flat_rows.append(
                            {
                                "model_tag": model_tag,
                                "dataset": dataset,
                                "config": config,
                                "series": col,
                                "tau": q.get("tau"),
                                "error": q["error"],
                            }
                        )
                        continue
                    flat_rows.append(
                        {
                            "model_tag": model_tag,
                            "dataset": dataset,
                            "config": config,
                            "series": col,
                            "tau": q["tau"],
                            "n": q["n"],
                            "rho": q["rho"],
                            "phi": q["phi"],
                            "z_t_qpp": q["z_t_qpp"],
                            "t_raw": q["t_raw"],
                            "delta2": q["delta2"],
                            "cv_1pct": q["cv_1pct"],
                            "cv_5pct": q["cv_5pct"],
                            "cv_10pct": q["cv_10pct"],
                            "reject_h0_5pct_qpp": q["reject_h0_5pct"],
                            "pp_stat": result.get("phillips_perron", {}).get("stat"),
                            "pp_pvalue": result.get("phillips_perron", {}).get("pvalue"),
                            "pp_reject_5pct": result.get("phillips_perron", {}).get("reject_h0_5pct"),
                        }
                    )

    flat = pd.DataFrame(flat_rows)
    flat_path = out_dir / "qpp_results_by_quantile.csv"
    flat.to_csv(flat_path, index=False)
    with open(out_dir / "qpp_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    # Compact reject-rate table
    if not flat.empty and "reject_h0_5pct_qpp" in flat.columns:
        pivot = (
            flat.dropna(subset=["reject_h0_5pct_qpp"])
            .groupby(["model_tag", "series", "tau"], as_index=False)["reject_h0_5pct_qpp"]
            .mean()
            .rename(columns={"reject_h0_5pct_qpp": "share_reject_unit_root_5pct"})
        )
        pivot.to_csv(out_dir / "qpp_reject_share.csv", index=False)
        print(pivot.to_string(index=False))

    print(f"\nWrote {flat_path}")
    print(f"Wrote {out_dir / 'qpp_summary.json'}")


if __name__ == "__main__":
    main()
