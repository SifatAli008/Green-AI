# How Much to Increase: Corpus + Compute (15 models × 7 QA sets)

**Current:** 5 models · 3 QA sets · **115 docs / 556 chunks** (PubMedQA-aligned)  
**Extended:** 15 models · 7 QA sets (6 DBs + MedQuAD short-Q)

---

## Short answer

| What | Must you increase? | How much? |
|------|--------------------|-----------|
| **Corpus for fair Retrieval** | **Yes** (for new tasks) | See tiers below |
| **Corpus because of 15 models** | **No** | Same index for all models |
| **GPU / run budget** | **Yes** | ~**10×** your current full grid (see compute) |

**Key idea:** models share one corpus. Corpus size grows with **QA task coverage**, not with model count.

---

## 1. Corpus — what “aligned” means

Your paper corpus is **PubMedQA-aligned** (112 PubMedQA-linked abstracts + 3 guidelines). That is why Retrieval helps PubMedQA and often hurts MedQA / MMLU-Med.

For 7 QA sets you need either:

- **A.** Keep 556 chunks and report Retrieval as *compact / PubMedQA-biased* (honest, limited), **or**  
- **B.** Grow the corpus so each new task has **some answer-bearing coverage** (recommended for extended research).

### Recommended corpus tiers

| Tier | Docs (approx) | Chunks (512 tok, ~100 overlap) | Aligned for | Use when |
|------|---------------|--------------------------------|-------------|----------|
| **T0 — Paper (keep)** | **115** | **556** | PubMedQA mainly | Continuity with published tables |
| **T1 — Extended aligned (recommended)** | **800–1,500** | **~4,000–8,000** | All 7 QA sets (partial) | Main extended study |
| **T2 — Large external (you already build)** | — | **~25,000** | Broad / MedQuAD+PubMed | Stress test; not “gold” per task |
| **T3 — Per-task gold slices** | task-specific | **+500–2,000 each** | Recall@K only | PubMedQA gold style per dataset |

### T1 build recipe (practical target)

Aim for **~1,000 documents → ~5,000–6,000 chunks**:

| Source | Target docs | Serves |
|--------|-------------|--------|
| Keep current 115 (PubMedQA + guidelines) | 115 | PubMedQA continuity |
| Extra PubMed abstracts (diverse MeSH) | +400–600 | MedQA / MMLU / MedMCQA topics |
| MedQuAD FAQ pages / consumer health | +150–250 | **MedQuAD short-Q** (S1) |
| Guideline / textbook-style open pages (NICE, CDC, WHO, NHS) | +50–100 | CareQA / Medbullets / exam facts |
| Optional: MedMCQA explanation texts (train only, no test leak) | +50–100 | Short exam topics |

**Chunking:** keep **512 tokens / 100 overlap** → expect **~5–6 chunks per long doc** on average → **~5,000–7,000 chunks** total.

That is roughly:

- **Documents:** 115 → **~1,000** (**~9×**)  
- **Chunks:** 556 → **~5,000–6,000** (**~9–11×**)

You do **not** need 15× corpus growth for 15 models.

### Alignment checklist (per QA set)

| QA set | Current 556 enough? | T1 (~5–6k chunks) | Gold Recall@K index? |
|--------|---------------------|-------------------|----------------------|
| PubMedQA | ✅ Yes (aligned) | ✅ Keep + don’t drop gold links | ✅ Keep gold index |
| MedQA | ❌ Weak | ✅ Better topic coverage | Optional (hard) |
| MMLU-Med | ❌ Weak | ✅ Better | Optional |
| MedMCQA | ❌ Weak | ✅ Better (short topics) | Optional |
| CareQA | ❌ Weak | ✅ Better | Optional |
| Medbullets | ❌ Weak | ✅ Better | Optional |
| MedQuAD | Partial (if in 25k) | ✅ Strong if MedQuAD docs included | Optional FAQ gold |

**Leakage rule:** never put **eval-question gold answers / held-out abstracts** into the generation corpus without declaring it (as you do for PubMedQA gold Recall@K).

---

## 2. Compute — 15 models × 7 QA × Retrieval

### Grid size

| Item | Current (paper-scale) | Extended |
|------|----------------------|----------|
| Models | 5 | **15** (**3×**) |
| QA sets | 3 | **7** (**~2.3×**) |
| Arms | 2 (NR + R) | 2 |
| **Forward passes (relative)** | 1× | **~3 × 2.3 = ~7×** base |
| + sample sweeps / faithfulness | — | often **~10×** total GPU time |

### Example main-run item counts

| Dataset | *n* per model per arm |
|---------|------------------------|
| MedQA | 334 |
| PubMedQA | 333 |
| MMLU-Med | 333 |
| MedMCQA | 400 |
| CareQA-EN | 400 |
| Medbullets | 400 |
| MedQuAD | 300 |
| **Sum** | **~2,500** items / model / arm |

Per model (NR + R): **~5,000** generations  
All 15 models: **~75,000** generations  

vs paper (~334+333+333)×2×5 ≈ **~10,000** generations → extended main run ≈ **~7–8×** more inferences.

### Rough T4 time (order of magnitude)

Assume ~2–4 s/query average (4-bit, short–medium decode):

| Scope | Generations | Wall time (1× T4) |
|-------|-------------|-------------------|
| Paper-scale | ~10k | ~6–11 hours |
| Extended main (15×7×2) | ~75k | **~40–85 hours** |
| + faithfulness judge on 3 models × 7 sets | +extra | +10–30 hours |
| + sample-size sweeps | +extra | can double again |

**Practical plan:** ~**2–4 full Kaggle GPU weeks** if run serially; less if parallel notebooks / Vast.

### VRAM

Corpus growth does **not** raise model VRAM. FAISS on CPU/RAM:

| Chunks | FAISS flat IP (float32, 384-d) | Host RAM (order) |
|--------|-------------------------------|------------------|
| 556 | tiny | &lt;0.1 GB |
| 6,000 | small | ~0.1–0.5 GB |
| 25,000 | fine on T4 host | ~0.5–2 GB |

Still fine for T4 notebooks.

---

## 3. What you should actually increase (decision)

### Minimum honest extension
- Models: 15  
- QA: 7  
- Corpus: **keep 556** for continuity tables + run Retrieval knowing only PubMedQA is aligned  
- Cost: **~7–8×** inference vs paper main run  

### Recommended (corpus-aligned extension)
- Models: 15  
- QA: 7  
- Corpus: **T1 ≈ 1,000 docs / 5,000–6,000 chunks** (**~10× chunks**) — default for the 15×7 grid when `chunks_paper_t1.jsonl` + `index_paper_t1.faiss` are present (`GP_CORPUS=paper_t1` / `--rag_corpus paper_t1`)  
- **Primary `rag_index`:** promote T1 → `chunks.jsonl` + `index.faiss` so **all models share one unbiased index** (`python build_all_rag_indexes.py --rebuild promote_t1`)  
- **Gold `rag_index_gold`:** even per-dataset slices (~800 chunks each for PubMedQA / MedQA / MMLU-Med / MedMCQA / MedQuAD / …) **+ T1 5500 background** (`python eval_benchmarks.py --build_gold_index kaggle_working/rag_index_gold --max_items 0`)  
- Keep **T0=556** as ablation (`GP_CORPUS=paper_556` / `--rag_paper_corpus`)  
- Optional **T2=25k** as “large index” arm (`GP_CORPUS=external`)  
- Build: `python build_all_rag_indexes.py --rebuild paper_t1`  
- Cost: same **~7–8×** generations; +1–2 days to build/embed T1 once  

### Full gold-aligned (expensive, optional)
- Per-task gold indexes like PubMedQA gold for MedQuAD / selected MedQA topics  
- Extra engineering; only if you need Recall@K claims on new sets  

---

## 4. One-page target numbers

| Knob | Now | Increase to | Factor |
|------|-----|-------------|--------|
| Models | 5 | **15** | **3×** |
| QA datasets | 3 | **7** | **~2.3×** |
| Paper corpus docs | 115 | **~1,000** (T1) | **~9×** |
| Paper corpus chunks | 556 | **~5,000–6,000** (T1) | **~9–11×** |
| Inference jobs (main) | ~10k | **~75k** | **~7–8×** |
| Host FAISS | 556 | 6k (or 25k) | still T4-OK |

**Bottom line:**  
- Increase **corpus ~10×** (115→~1k docs, 556→~5–6k chunks) for multi-task alignment.  
- Increase **compute ~8–10×** for 15 models × 7 QA × NR/R.  
- Do **not** scale corpus by 15× just because you have 15 models.

---

*See also: `research_shortlist_15_models.md`, `research_datasets_6plus1.md`.*
