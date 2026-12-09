"""Persisted statistical checks for the BGE-vs-MedCPT / fusion evaluation.

1. Holm-Bonferroni correction over Experiment 1 (BGE vs MedCPT) bootstrap p-values.
2. Cluster bootstrap by original query (qi) for the fusion comparisons, which is the
   correct resampling unit because one query can supply several query-domain pairs.

Writes stats_checks.json and prints a human-readable table.
"""
import csv, json
import numpy as np

res = json.load(open("bge_vs_medcpt_results.json"))
METRICS = ["recall", "hit", "mrr", "ndcg"]

# ---------- 1. Holm over Experiment 1 ----------
tests = []
for region, block in list(res["by_domain"].items()) + [("ALL(pooled)", res["all_domains"])]:
    for met in METRICS:
        key = f"bge_minus_medcpt_{met}@3"
        d = block.get(key)
        if not d:
            continue
        tests.append({
            "region": region,
            "metric": f"{met}@3",
            "delta": d["delta"],
            "ci_low": d["ci_low"],
            "ci_high": d["ci_high"],
            "p": d["p_boot_two_sided"],
        })

order = sorted(range(len(tests)), key=lambda i: tests[i]["p"])
m = len(tests)
running = 0.0
for rank, i in enumerate(order):
    adj = min(1.0, (m - rank) * tests[i]["p"])
    running = max(running, adj)
    tests[i]["p_holm"] = running
    tests[i]["rank"] = rank + 1

print(f"Experiment 1: {m} tests (5 strata + pooled x 4 metrics), Holm step-down")
print(f"{'region':24s} {'metric':8s} {'delta':>8s} {'p':>7s} {'p_holm':>7s}  sig")
for t in sorted(tests, key=lambda t: t["p"]):
    print(f"{t['region']:24s} {t['metric']:8s} {t['delta']:+.4f} {t['p']:.4f} "
          f"{t['p_holm']:.4f}  {'YES' if t['p_holm'] < 0.05 else 'no'}")

# ---------- 2. Cluster bootstrap by query ----------
rows = list(csv.DictReader(open("fusion_multik_per_query.csv")))
byc = {}
for i, r in enumerate(rows):
    byc.setdefault(int(r["qi"]), []).append(i)
clusters = sorted(byc)
print(f"\nCluster bootstrap: {len(rows)} query-domain pairs from {len(clusters)} distinct queries")

PAIRS = [("cfgB", "bm25"), ("cfgB", "cfgA"), ("cfgC", "cfgB"), ("cfgD", "cfgC")]
KS = [3, 10]
METS = ["ndcg", "mrr", "recall"]
rng = np.random.default_rng(42)
NBOOT = 2000
boot = {p: {f"{mt}@{k}": [] for mt in METS for k in KS} for p in PAIRS}

for _ in range(NBOOT):
    samp = rng.choice(clusters, size=len(clusters), replace=True)
    idx = [i for c in samp for i in byc[c]]
    for hi, lo in PAIRS:
        for mt in METS:
            for k in KS:
                key = f"{mt}@{k}"
                a = np.array([float(rows[i][f"{hi}_{key}"]) for i in idx])
                b = np.array([float(rows[i][f"{lo}_{key}"]) for i in idx])
                boot[(hi, lo)][key].append(a.mean() - b.mean())

cluster_out = {}
print(f"\n{'comparison':16s} {'metric':10s} {'naive':>8s} {'clusterCI':>22s} {'p_cluster':>10s}  {'p_naive':>7s}")
for hi, lo in PAIRS:
    for mt in METS:
        for k in KS:
            key = f"{mt}@{k}"
            d = np.array(boot[(hi, lo)][key])
            naive = float(np.mean([float(rows[i][f"{hi}_{key}"]) - float(rows[i][f"{lo}_{key}"])
                                   for i in range(len(rows))]))
            lo_ci, hi_ci = np.percentile(d, [2.5, 97.5])
            p_cluster = 2 * min((d <= 0).mean(), (d >= 0).mean())
            j = res  # naive p from the stored pooled comparison
            pmap = {"cfgB_minus_bm25": ("cfgB", "bm25")}
            naive_p = None
            comp = json.load(open("fusion_multik_results.json"))["pooled"]["comparisons"]
            name = f"{hi}_minus_{lo}"
            if name in comp and key in comp[name]:
                naive_p = comp[name][key]["p_boot_two_sided"]
            print(f"{hi + ' vs ' + lo:16s} {key:10s} {naive:+.4f} [{lo_ci:+.4f},{hi_ci:+.4f}] "
                  f"{p_cluster:>10.4f}  {('%.3f' % naive_p) if naive_p is not None else '   -':>7s}")
            cluster_out[f"{hi}_minus_{lo}_{key}"] = {
                "naive_delta": naive,
                "cluster_ci_low": float(lo_ci),
                "cluster_ci_high": float(hi_ci),
                "p_cluster": float(p_cluster),
                "p_naive_pair_bootstrap": naive_p,
            }

json.dump({"experiment1_holm": tests, "cluster_bootstrap": cluster_out,
           "n_boot": NBOOT, "n_clusters": len(clusters),
           "n_pairs": len(rows)}, open("stats_checks.json", "w"), indent=2)
print("\nwrote stats_checks.json")
