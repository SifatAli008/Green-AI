# Extended QA Datasets — 6 Databases + 1 Short-Question Set

**Current paper:** 3 databases (MedQA · PubMedQA · MMLU-Med)  
**Extended research:** **6 databases** + **1 short-question dataset**  
**Models:** same 15-model shortlist · No-Retrieval vs Retrieval · T4 4-bit

---

## Overview

| Role | # | Dataset | Type | Why for your work |
|------|---|---------|------|-------------------|
| Keep | 1 | MedQA-USMLE | Long exam MCQ | Clinical reasoning (already done) |
| Keep | 2 | PubMedQA | Literature yes/no/maybe | Retrieval-aligned evidence QA (already done) |
| Keep | 3 | MMLU-Medical | Broad medical MCQ | Knowledge coverage (already done) |
| **New** | 4 | MedMCQA | Short exam MCQ | Indian PG exams; short stems; already in harness |
| **New** | 5 | CareQA (EN closed) | Healthcare exam MCQ | Modern CareQA; used with Aloe; EN translation |
| **New** | 6 | Medbullets | Hard clinical MCQ | Harder than licensing exams; explanation-rich |
| **+ Short-Q** | S1 | MedQuAD (short FAQ) | Short open / FAQ QA | Consumer/community health style; latency & energy microbench |

Total evaluation surfaces: **7** (6 main + 1 short-Q).

---

## The 6 databases (detail)

### 1. MedQA-USMLE *(keep)*
| | |
|--|--|
| **HF / source** | `nnilayy/medqa-usmle` (or GBaker/MedQA-USMLE) |
| **Format** | 4-option MCQ |
| **Question length** | Medium–long clinical vignettes |
| **Main *n* (suggested)** | ~334 (match paper) |
| **Retrieval** | Usually weak on compact abstract corpus (your finding) |
| **Primary metrics** | Accuracy · faithfulness · energy |

### 2. PubMedQA *(keep)*
| | |
|--|--|
| **HF / source** | `pubmed_qa` (`pqa_labeled` / artificial as needed) |
| **Format** | yes / no / maybe |
| **Question length** | Medium (abstract-grounded) |
| **Main *n*** | ~200–333 (match paper) |
| **Retrieval** | Strongest Retrieval benefit in your study |
| **Primary metrics** | Accuracy · Recall@K · faithfulness |

### 3. MMLU-Medical *(keep)*
| | |
|--|--|
| **HF / source** | `cais/mmlu` — 6 medical subjects |
| **Format** | 4-option MCQ |
| **Question length** | Short–medium knowledge items |
| **Main *n*** | ~333 |
| **Retrieval** | Unstable / often negative in your LLM arm |
| **Primary metrics** | Accuracy · energy |

### 4. MedMCQA *(new — database #4)*
| | |
|--|--|
| **HF / source** | `medmcqa` / `openlifescienceai/medmcqa` |
| **Format** | 4-option MCQ (AIIMS / NEET-PG) |
| **Question length** | **Short** (~12.8 tokens avg stem) |
| **Main *n* (suggested)** | 333–500 from **dev** (NEET-PG) or test |
| **Retrieval** | Expect modest / mixed (exam knowledge, not abstract-aligned) |
| **Fit** | Already optional in `eval_benchmarks.py` (`--benchmark medmcqa`) |
| **Primary metrics** | Accuracy · latency (short prompts) |

### 5. CareQA — English closed *(new — database #5)*
| | |
|--|--|
| **HF / source** | `HPAI-BSC/CareQA` (closed-ended EN) |
| **Format** | Multichoice (~5.6k EN/ES pairs; use EN) |
| **Question length** | Medium exam-style |
| **Main *n* (suggested)** | 300–500 stratified by category |
| **Retrieval** | Mixed; good external validity vs Aloe literature |
| **Fit** | Pairs well with Qwen2.5-Aloe-Beta-7B in your 15-model list |
| **Primary metrics** | Accuracy · faithfulness subset |

### 6. Medbullets *(new — database #6)*
| | |
|--|--|
| **HF / source** | Medbullets / JAMA-challenge releases (NAACL 2025 medical explaining QA) |
| **Format** | MCQ + expert explanations |
| **Question length** | Medium–long clinical |
| **Main *n* (suggested)** | All available or ≤500 |
| **Retrieval** | Hard cases; retrieval may help explanations more than labels |
| **Fit** | Stress-test clinical reasoning beyond USMLE-style MedQA |
| **Primary metrics** | Accuracy · explanation faithfulness (optional) |

---

## +1 Short-question dataset (S1)

### MedQuAD — short consumer / FAQ medical QA
| | |
|--|--|
| **Role** | Dedicated **short-question** arm (not a 4-option exam board) |
| **HF / source** | MedQuAD (NIH / consumer medical FAQ pairs); or Kaggle MedQuAD mirrors |
| **Format** | Short question → short answer (open or extractive) |
| **Question length** | Typically **1 short sentence** (FAQ style) |
| **Main *n* (suggested)** | 200–500 |
| **Why** | Matches your paper’s *community health guidance* use case; cheap latency/energy probe; different from exam MCQ |
| **Retrieval** | Good fit for guideline/PubMed chunk retrieval (symptom / drug FAQ) |
| **Primary metrics** | Exact / semantic match or LLM-judge · **tokens/s** · **J/query** · VRAM |

**Fallback if MedQuAD packaging is awkward:** use a **short-stem filter** of MedMCQA (stem ≤ 20 tokens) as S1-alt — but prefer MedQuAD so S1 is truly FAQ/open, not another exam MCQ.

---

## Suggested sample sizes (extended run)

| Dataset | Priority *n* | Full sweep (optional) |
|---------|--------------|------------------------|
| MedQA | 334 | 100 / 250 / 500 |
| PubMedQA | 333 | 100 / 250 / 500 / 1000 |
| MMLU-Med | 333 | 100 / 250 / 500 |
| MedMCQA | 400 | 100 / 250 / 500 |
| CareQA-EN | 400 | 100 / 250 / 500 |
| Medbullets | ≤500 | all |
| **MedQuAD (short)** | **300** | 100 / 300 / 500 |

Same seed, same decoding, same corpus for all Retrieval arms.

---

## What each new set adds (research story)

| Dataset | New claim you can make |
|---------|-------------------------|
| MedMCQA | Results hold on **short exam stems** (different geography / exam culture) |
| CareQA | Results hold on a **2020–2024 healthcare training** exam set |
| Medbullets | Results hold on **harder clinical** items with explanations |
| MedQuAD | SLM vs LLM + Retrieval on **short community FAQ** questions (latency/energy) |

Together with MedQA / PubMedQA / MMLU-Med → **task diversity**: exam · literature · knowledge · short-exam · modern care exam · hard clinical · consumer FAQ.

---

## GPU / harness notes (T4)

1. MedMCQA + MedQuAD are **cheapest** (short prompts) — run these first when testing new models.  
2. Medbullets + MedQA are **longest** — watch KV cache / OOM under Retrieval.  
3. Wire MedMCQA via existing `--benchmark medmcqa`.  
4. Add CareQA / Medbullets / MedQuAD loaders next to MedQA in `eval_benchmarks.py` (same MCQ scoring path where possible).  
5. Keep Retrieval corpus fixed (115 docs / 556 chunks) so deltas stay comparable; do **not** claim gold-aligned Recall@K except on PubMedQA gold index.

---

## Minimal Phase-1 vs Phase-2

**Phase 1 (must):** 6 databases on all 15 models, No-Retrieval + Retrieval, accuracy only.  
**Phase 2:** faithfulness on MedGemma + Llama (+ optional Meerkat) across 6 DBs.  
**Phase 3:** MedQuAD short-Q energy/latency table for all 15 (or top 8).

---

## Not chosen (and why)

| Dataset | Why parked |
|---------|------------|
| LiveQA | Older TREC; harder packaging |
| HeadQA | Less cited in recent medical LLM tables |
| AfriMedQA | Excellent for multilingual Phase-2; bigger scope |
| JAMA Clinical Challenge | Pair with Medbullets later if needed |
| BioASQ | More IR/complex; heavier than your compact corpus story |

---

*Locked with the 15-model list in `research_shortlist_15_models.md`.*
