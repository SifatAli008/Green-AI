"""Generate charts from the updated SLM vs LLM Medical QA Report (5 models)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

OUT = Path(__file__).resolve().parent
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

short = ["Llama3.1-8B", "Internist-7B", "MediPhi", "MedGemma-4B", "Mistral-7B"]
labels = [
    "Llama3.1-8B\n(LLM)",
    "Internist-7B\n(SLM)",
    "MediPhi\n(SLM)",
    "MedGemma-4B\n(SLM)",
    "Mistral-7B\n(LLM)",
]
norag_mean = [65.90, 62.77, 62.57, 61.47, 52.17]
medqa_n = [59.0, 55.7, 51.8, 50.0, 49.4]
pubmed_n = [75.0, 66.5, 63.5, 72.5, 48.5]
mmlu_n = [63.7, 66.1, 72.4, 61.9, 58.6]
pubmed_r = [77.0, 68.0, 73.5, 79.0, 67.5]

NORAG_C = "#c44e52"
RAG_C = "#55a868"
LLM_C = "#7b4f9e"
SLM_C = "#4c72b0"


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print("wrote", name)


# Fig 3.1 — Mean No-RAG accuracy (ranked)
order = np.argsort(norag_mean)[::-1]
sorted_labels = [labels[i] for i in order]
sorted_vals = [norag_mean[i] for i in order]
fig, ax = plt.subplots(figsize=(7.0, 3.8))
bars = ax.bar(range(len(sorted_labels)), sorted_vals, color=NORAG_C, edgecolor="white")
ax.set_ylabel("Mean No-RAG accuracy across 3 benchmarks (%)")
ax.set_title("Mean No-RAG Accuracy Across Three Benchmarks (5 models)")
ax.set_xticks(range(len(sorted_labels)))
ax.set_xticklabels(sorted_labels)
ax.set_ylim(0, 75)
ax.yaxis.grid(True, alpha=0.3)
ax.set_axisbelow(True)
for bar in bars:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.0f}", ha="center", va="bottom", fontsize=8)
save(fig, "fig_model_accuracy_norag_rag")

# Fig 3.2 — No-RAG by benchmark
fig, ax = plt.subplots(figsize=(7.5, 4.2))
benchmarks = ["MedQA-USMLE", "PubMedQA", "MMLU-Med"]
data = [medqa_n, pubmed_n, mmlu_n]
n_m = len(short)
x = np.arange(len(benchmarks))
w = 0.15
colors = ["#4c72b0", "#dd8452", "#55a868", "#8172b3", "#937860"]
for i, (name, color) in enumerate(zip(short, colors)):
    vals = [data[b][i] for b in range(len(benchmarks))]
    ax.bar(x + (i - (n_m - 1) / 2) * w, vals, w, label=name, color=color, edgecolor="white")
ax.set_ylabel("Accuracy (%)")
ax.set_title("No-RAG Accuracy by Benchmark and Model")
ax.set_xticks(x)
ax.set_xticklabels(benchmarks)
ax.set_ylim(0, 85)
ax.legend(frameon=False, ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.0))
ax.yaxis.grid(True, alpha=0.3)
ax.set_axisbelow(True)
save(fig, "fig_norag_by_benchmark")

# Fig 4.1 — PubMedQA No-RAG vs RAG
fig, ax = plt.subplots(figsize=(7.2, 4.0))
x = np.arange(len(labels))
w = 0.36
b1 = ax.bar(x - w / 2, pubmed_n, w, label="No-RAG", color=NORAG_C, edgecolor="white")
b2 = ax.bar(x + w / 2, pubmed_r, w, label="RAG", color=RAG_C, edgecolor="white")
ax.set_ylabel("PubMedQA accuracy (%)")
ax.set_title("PubMedQA Accuracy: No-RAG vs RAG (all 5 models improve)")
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylim(0, 90)
ax.legend(frameon=False, loc="upper left")
ax.yaxis.grid(True, alpha=0.3)
ax.set_axisbelow(True)
for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7)
save(fig, "fig_pubmedqa_rag")

# Fig 4.2 — Mean RAG delta by benchmark (SLM vs LLM study)
fig, ax = plt.subplots(figsize=(6.5, 3.8))
benchmarks2 = ["MedQA", "MMLU-Med", "PubMedQA"]
slm_delta = [-5.27, 1.02, 9.20]
llm_delta = [-7.54, -14.17, 6.71]
x = np.arange(len(benchmarks2))
w = 0.35
ax.bar(x - w / 2, slm_delta, w, label="SLM study", color=SLM_C, edgecolor="white")
ax.bar(x + w / 2, llm_delta, w, label="LLM study", color=LLM_C, edgecolor="white")
ax.axhline(0, color="#333", lw=0.8)
ax.set_ylabel("Mean RAG delta (pp)")
ax.set_title("Mean RAG Accuracy Delta by Benchmark\n(averaged across all tested sample sizes)")
ax.set_xticks(x)
ax.set_xticklabels(benchmarks2)
ax.legend(frameon=False)
ax.yaxis.grid(True, alpha=0.3)
ax.set_axisbelow(True)
for i, (s, l) in enumerate(zip(slm_delta, llm_delta)):
    ax.text(i - w / 2, s + (0.4 if s >= 0 else -0.8), f"{s:+.1f}", ha="center", va="bottom" if s >= 0 else "top", fontsize=8)
    ax.text(i + w / 2, l + (0.4 if l >= 0 else -0.8), f"{l:+.1f}", ha="center", va="bottom" if l >= 0 else "top", fontsize=8)
save(fig, "fig_rag_delta_by_benchmark")

# Fig 5.1 SLM — requested n labels
slm_req = [100, 250, 500, 1000]
slm_nr = [51.52, 55.82, 60.64, 62.67]
slm_r = [56.57, 57.83, 61.04, 61.87]
fig, ax = plt.subplots(figsize=(6.0, 3.8))
ax.plot(slm_req, slm_nr, "-o", color=NORAG_C, label="No-RAG", lw=2, ms=7)
ax.plot(slm_req, slm_r, "-o", color=RAG_C, label="RAG", lw=2, ms=7)
ax.set_xlabel("Requested evaluation sample size")
ax.set_ylabel("Average accuracy across 3 benchmarks (%)")
ax.set_title(
    "SLM Study: Accuracy vs Evaluation Sample Size\n"
    "(RAG advantage shrinks and reverses by n=1,000)"
)
ax.set_xticks(slm_req)
ax.legend(frameon=False)
ax.grid(True, alpha=0.3)
save(fig, "fig_slm_accuracy_vs_n")

# Fig 5.2 LLM
llm_n = [100, 250, 500, 1000, 2500]
llm_nr = [61.62, 65.86, 66.27, 66.37, 67.87]
llm_r = [57.58, 61.45, 60.84, 60.83, 62.29]
fig, ax = plt.subplots(figsize=(6.0, 3.8))
ax.plot(llm_n, llm_nr, "-o", color=NORAG_C, label="No-RAG", lw=2, ms=7)
ax.plot(llm_n, llm_r, "-o", color=RAG_C, label="RAG", lw=2, ms=7)
ax.set_xlabel("Evaluation sample size (n per benchmark)")
ax.set_ylabel("Average accuracy across 3 benchmarks (%)")
ax.set_title(
    "LLM Study: Accuracy vs Evaluation Sample Size\n"
    "(No-RAG outperforms RAG at every sample size)"
)
ax.set_xscale("log")
ax.set_xticks(llm_n)
ax.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda v, _: f"{int(v)}"))
ax.legend(frameon=False)
ax.grid(True, alpha=0.3, which="both")
save(fig, "fig_llm_accuracy_vs_n")

# Fig 6.1 Faithfulness
cats = [
    "No-RAG\nMedGemma-4B",
    "No-RAG\nLlama3.1-8B",
    "RAG\nMedGemma-4B",
    "RAG\nLlama3.1-8B",
]
faith = [98.11, 56.66, 76.29, 11.23]
hall = [1.89, 43.34, 23.71, 88.77]
fig, ax = plt.subplots(figsize=(6.4, 4.0))
x = np.arange(len(cats))
ax.bar(x, faith, color=RAG_C, label="Mean faithfulness (%)", edgecolor="white")
ax.bar(x, hall, bottom=faith, color=NORAG_C, label="Mean hallucination rate (%)", edgecolor="white")
ax.set_ylabel("% of responses")
ax.set_title(
    "Response Faithfulness vs Hallucination Rate:\nMedGemma-4B vs Meta-Llama-3.1-8B"
)
ax.set_xticks(x)
ax.set_xticklabels(cats)
ax.set_ylim(0, 100)
ax.legend(frameon=False, loc="upper right")
ax.yaxis.grid(True, alpha=0.3)
ax.set_axisbelow(True)
save(fig, "fig_faithfulness_hallucination")

# Fig 8.1 Energy
bmarks = ["MedQA", "MMLU-Med", "PubMedQA"]
slm_nr_e = [87.08, 84.63, 59.13]
slm_r_e = [124.70, 130.48, 93.76]
llm_nr_e = [82.05, 77.14, 54.02]
llm_r_e = [116.90, 122.05, 87.18]
fig, ax = plt.subplots(figsize=(6.8, 4.0))
x = np.arange(len(bmarks))
w = 0.2
ax.bar(x - 1.5 * w, slm_nr_e, w, label="SLM No-RAG", color="#9ecae1")
ax.bar(x - 0.5 * w, slm_r_e, w, label="SLM RAG", color="#3182bd")
ax.bar(x + 0.5 * w, llm_nr_e, w, label="LLM No-RAG", color="#c7b0e0")
ax.bar(x + 1.5 * w, llm_r_e, w, label="LLM RAG", color="#6a51a3")
ax.set_ylabel("Mean energy per query (Joules)")
ax.set_title("Energy Consumption per Query: SLM vs LLM, No-RAG vs RAG (Tesla T4)")
ax.set_xticks(x)
ax.set_xticklabels(bmarks)
ax.legend(frameon=False, fontsize=8, ncol=2)
ax.yaxis.grid(True, alpha=0.3)
ax.set_axisbelow(True)
save(fig, "fig_energy_per_query")

# Fig 8.2 Hardware
metrics = ["Peak VRAM\nused (%)", "GPU\nutilization (%)", "GPU power\ndraw (W)"]
slm_h = [33.4, 11.0, 54.0]
llm_h = [62.6, 78.0, 62.1]
fig, ax = plt.subplots(figsize=(6.2, 4.0))
x = np.arange(len(metrics))
w = 0.35
b1 = ax.bar(x - w / 2, slm_h, w, label="SLM run (MedGemma-4B class)", color="#4c72b0")
b2 = ax.bar(x + w / 2, llm_h, w, label="LLM run (Llama-3.1-8B class)", color="#7b4f9e")
ax.set_ylabel("Value (% for VRAM/util; Watts for power)")
ax.set_title("End-of-Run Hardware Footprint on Tesla T4: SLM vs LLM")
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.legend(frameon=False, fontsize=8)
ax.yaxis.grid(True, alpha=0.3)
ax.set_axisbelow(True)
for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 1.2,
            f"{h:.1f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
save(fig, "fig_hardware_footprint")

print("ALL DONE")
