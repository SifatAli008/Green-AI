# Research Shortlist — 15 Models (Extended Study)

**Study:** Medical QA · No-Retrieval vs Retrieval · faithfulness · energy  
**Hardware:** Tesla T4 15 GB · 4-bit · same harness as current paper  
**Design:** **5 general LLMs + 10 medical SLMs**. No VLMs (Hulu/Lingshu) in this list.  
**Datasets:** extended from 3 → **6 databases + 1 short-question set** — see [`research_datasets_6plus1.md`](research_datasets_6plus1.md).  
**Harness:** `run_vast_l4_benchmarks.py` → `--model_set research15`

---

## The 15 models

### A. General LLMs (5)

| # | Model | Class | Params | HF id | T4 4-bit | Role | Status |
|---|-------|-------|--------|-------|----------|------|--------|
| 1 | Llama-3.1-8B-Instruct | General LLM | 8B | `meta-llama/Llama-3.1-8B-Instruct` | ✅ ~5–9 GB | General baseline; faithfulness contrast | **Done** (paper) |
| 2 | Mistral-7B-Instruct-v0.3 | General LLM | 7B | `mistralai/Mistral-7B-Instruct-v0.3` | ✅ ~4–6 GB | General baseline; Retrieval gain on PubMedQA | **Done** (paper) |
| 3 | Gemma-2-9B-it | General LLM | 9B | `google/gemma-2-9b-it` | ✅ ~6–10 GB | Strong open general peer (paper8 carry-over) | **New** to 15 |
| 4 | Qwen2.5-7B-Instruct | General LLM | 7B | `Qwen/Qwen2.5-7B-Instruct` | ✅ ~4–6 GB | Modern open 7B general baseline | **New** |
| 5 | Llama-3.2-3B-Instruct | General LLM | 3B | `meta-llama/Llama-3.2-3B-Instruct` | ✅ ~2–4 GB | Small general arm (energy / size sweep) | **New** |

### B. Medical SLMs (10)

| # | Model | Class | Params | HF id | T4 4-bit | Role | Status |
|---|-------|-------|--------|-------|----------|------|--------|
| 6 | InternistAI base-7b-v0.2 | Medical SLM | 7B | `internistai/base-7b-v0.2` | ✅ ~4–6 GB | Peer-reviewed medical 7B | **Done** (paper) |
| 7 | MediPhi-Instruct | Medical SLM | ~3.8B | `microsoft/MediPhi-Instruct` | ✅ ~2.5–4 GB | Smallest clinical; energy / MMLU-Med | **Done** (paper) |
| 8 | MedGemma-4B-it | Medical SLM | 4B | `google/medgemma-4b-it` | ✅ ~3–5 GB | Faithfulness leader in your data | **Done** (paper) |
| 9 | MedGemma-1.5-4B-it | Medical SLM | 4B | `google/medgemma-1.5-4b-it` | ✅ ~3–5 GB | Version upgrade vs #8 | **New** |
| 10 | Meerkat-7B-v1.0 | Medical SLM | 7B | `dmis-lab/meerkat-7b-v1.0` | ✅ ~4–6 GB | Strong peer-reviewed MedQA/USMLE SLM | **New** |
| 11 | Meerkat-8B | Medical SLM | 8B | `dmis-lab/llama-3-meerkat-8b-v1.0` | ✅ ~5–7 GB | Stronger Meerkat vs Llama-3.1-8B | **New** |
| 12 | BioMistral-7B-DARE | Medical SLM | 7B | `BioMistral/BioMistral-7B-DARE` | ✅ ~4–6 GB | Fully open medical merge | **New** |
| 13 | OpenBioLLM-8B | Medical SLM | 8B | `aaditya/Llama3-OpenBioLLM-8B` | ✅ ~5–8 GB | Popular Llama-3 medical 8B peer | **New** |
| 14 | Qwen2.5-Aloe-Beta-7B | Medical SLM | 7B | `HPAI-BSC/Qwen2.5-Aloe-Beta-7B` | ✅ ~4–6 GB | Healthcare; Retrieval-aligned | **New** |
| 15 | Med42-v2 Llama3-8B | Medical SLM | 8B | `m42-health/Llama3-Med42-8B` | ✅ ~5–8 GB | Clinical instruct suite (public Hub id) | **New** |

**Counts:** **5 general LLMs · 10 medical SLMs** · all T4-feasible at 4-bit.

**Short names (harness):** `Llama31_8B`, `Mistral7B`, `Gemma2_9B`, `Qwen25_7B`, `Llama32_3B`, `Internist7B`, `MediPhi`, `MedGemma4B`, `MedGemma15_4B`, `Meerkat7B`, `Meerkat8B`, `BioMistral7B`, `OpenBioLLM8B`, `AloeBeta7B`, `Med42v2_8B`.

---

## Why this 5 + 10 split

1. **Continuity** — keep paper Llama / Mistral / Internist / MediPhi / MedGemma-4B.  
2. **Stronger LLM arm** — Gemma-2-9B + Qwen2.5-7B + Llama-3.2-3B so general vs medical is not under-powered (was only 2 LLMs).  
3. **Version control** — MedGemma 1.5 vs 4B.  
4. **Peer medical SLMs** — Meerkat 7B/8B, BioMistral, OpenBioLLM, Aloe, Med42.  
5. **Size sweep** — ~3B → 9B across LLM and SLM families.

### Moved out of the 15 (still available for Phase-2 / ablation)

| Model | Why parked from main 15 |
|-------|-------------------------|
| Meditron-7B | Legacy 2023; lower priority vs OpenBioLLM/Med42 |
| AFM-4.5B-OpenMed | Edge niche; MediPhi covers small clinical arm |
| Apertus-8B-MeditronFO | Green-AI appendix later |

---

## Suggested protocol

For **each** of the 15 models: No-Retrieval + Retrieval on the 6+1 QA sets (see datasets doc).  
Priority if GPU-limited: finish paper 5 → Meerkat / BioMistral / MedGemma-1.5 → remaining SLMs → new LLMs (Gemma-2-9B, Qwen2.5-7B, Llama-3.2-3B).

---

## Not in the 15 (parked)

Hulu-Med-4B/7B, Lingshu-7B, HuatuoGPT-V, Tanit-Med-8B, MedFound-7B, HuatuoGPT-o1-8B, BioMedLM, PMC-LLaMA, Med-R², Meditron-7B, AFM-4.5B, Apertus-8B-MeditronFO.
