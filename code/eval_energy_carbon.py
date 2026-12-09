"""
Energy and carbon accounting for evaluation.
- Single source of truth: measurement_config.py (NVML-based per-query kWh).
- No silent token-proxy fallback: if the config is unavailable, fail loudly.
- Per-query energy is mapped from strategy labels (SLM/LLM x NoRAG/RAG) to the
  measured GPU telemetry values; J/query is derived as kWh * 3.6e6.
"""
import json
from typing import Dict, List, Optional

try:
    from measurement_config import (
        ENERGY_KWH_PER_QUERY_SLM_NORAG,
        ENERGY_KWH_PER_QUERY_SLM_RAG,
        ENERGY_KWH_PER_QUERY_LLM_NORAG,
        ENERGY_KWH_PER_QUERY_LLM_RAG,
        ENERGY_KWH_PER_QUERY_ROUTING,
        CARBON_INTENSITY_KG_PER_KWH,
    )
except ImportError as _e:
    raise RuntimeError(
        "measurement_config.py is not importable. Energy figures must come from the "
        "NVML-based per-query constants defined there; refusing to fall back to a "
        "token-proxy estimate (see gate_check.py GATE 1)."
    ) from _e

MEASURED_KWH_PER_QUERY: Dict[str, float] = {
    "SLM_NoRAG": ENERGY_KWH_PER_QUERY_SLM_NORAG,
    "SLM_RAG": ENERGY_KWH_PER_QUERY_SLM_RAG,
    "LLM_NoRAG": ENERGY_KWH_PER_QUERY_LLM_NORAG,
    "LLM_RAG": ENERGY_KWH_PER_QUERY_LLM_RAG,
    "Routing_Hybrid": ENERGY_KWH_PER_QUERY_ROUTING,
}


def strategy_from_result(result: Dict) -> str:
    """Map a result dict (model + rag flags) to a strategy key."""
    model = str(result.get("model", "")).lower()
    rag = bool(result.get("rag", False))
    if "rout" in model or "hybrid" in model:
        return "Routing_Hybrid"
    if model.startswith("llm"):
        return "LLM_RAG" if rag else "LLM_NoRAG"
    return "SLM_RAG" if rag else "SLM_NoRAG"


def kwh_per_query_for(result: Dict) -> float:
    """Measured per-query kWh for one result, from the strategy it belongs to."""
    return MEASURED_KWH_PER_QUERY[strategy_from_result(result)]


def carbon_kg_from_energy(kwh: float) -> float:
    """CO2e (kg) from energy (kWh) using U.S. grid intensity."""
    return kwh * CARBON_INTENSITY_KG_PER_KWH


def carbon_savings_per_million_queries(baseline_kwh_per_query: float, our_kwh_per_query: float) -> float:
    """kg CO2e saved per million queries = (baseline - our) * 1e6 * intensity."""
    saved_kwh = (baseline_kwh_per_query - our_kwh_per_query) * 1e6
    return saved_kwh * CARBON_INTENSITY_KG_PER_KWH


def energy_kwh_from_tokens(n_tokens: int) -> float:
    """Deprecated: token-proxy energy is disabled (no silent fallback).

    Use aggregate_energy_carbon() with per-query measured kWh from
    measurement_config.py, or kwh_per_query_for() for a single result.
    """
    raise NotImplementedError(
        "Token-proxy energy is disabled. Use aggregate_energy_carbon() with per-query "
        "measured kWh from measurement_config.py (NVML), or kwh_per_query_for()."
    )


def aggregate_energy_carbon(
    results: List[Dict],
    token_key: str = "response_tokens",
) -> Dict:
    """
    Aggregate per-query measured energy. Each result needs 'model' and 'rag'
    keys (or a 'Routing_Hybrid'-style model name) so a strategy can be mapped.
    Returns: n_queries, total kWh/J, mean per query, and CO2e.
    """
    per_query = [MEASURED_KWH_PER_QUERY[strategy_from_result(r)] for r in results]
    n = len(per_query)
    total_kwh = sum(per_query)
    by_strategy: Dict[str, int] = {}
    for r in results:
        s = strategy_from_result(r)
        by_strategy[s] = by_strategy.get(s, 0) + 1
    return {
        "n_queries": n,
        "total_kwh": round(total_kwh, 6),
        "total_joules": round(total_kwh * 3.6e6, 1),
        "mean_kwh_per_query": round(total_kwh / n, 8) if n else 0.0,
        "mean_j_per_query": round(total_kwh / n * 3.6e6, 1) if n else 0.0,
        "total_kg_co2e": round(carbon_kg_from_energy(total_kwh), 6),
        "queries_by_strategy": by_strategy,
        "carbon_intensity_kg_per_kWh": CARBON_INTENSITY_KG_PER_KWH,
        "note": "Per-query measured GPU energy (NVML) from measurement_config.py; not a token proxy.",
    }


def try_nvml_power() -> Optional[float]:
    """If pynvml available and GPU present, return current power draw (W). Else None."""
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        w = pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0  # mW -> W
        pynvml.nvmlShutdown()
        return w
    except Exception:
        return None


if __name__ == "__main__":
    # Example: one query per strategy
    fake_results = [
        {"model": "slm", "rag": False},
        {"model": "slm", "rag": True},
        {"model": "llm", "rag": False},
        {"model": "llm", "rag": True},
    ]
    agg = aggregate_energy_carbon(fake_results)
    print("Energy/carbon aggregate:", json.dumps(agg, indent=2))
    w = try_nvml_power()
    print("NVML power (W):", w if w is not None else "not available")
