# Shortlist of 30 Medical / General Models (English)

> **Active research set:** use the locked **15-model** list in [`research_shortlist_15_models.md`](research_shortlist_15_models.md). This file is the wider pool.

**Target work:** medical QA (MedQA / PubMedQA / MMLU-Med), No-Retrieval vs Retrieval, faithfulness, energy on **Tesla T4 15 GB** with **4-bit** quantization (Kaggle / commodity GPU).

**GPU legend**
- **T4 fit:** estimated VRAM with 4-bit + modest context (≤2–4k) + retrieval prompt overhead
- ✅ comfortable on T4 · ⚠️ tight / short context only · ❌ not practical for your text-QA harness

**Fit for your work (short):** how well the model matches *text* medical QA + Retrieval comparison (not imaging-first VLMs unless noted).

---

## Tier A — Primary for your paper / same protocol

| # | Model | Params | Released | 4-bit VRAM | T4 15GB | Fit for your work | Notes |
|---|-------|--------|----------|------------|---------|-------------------|-------|
| 1 | Meerkat-7B-v1.0 | 7B | Apr 2024 | ~4–6 GB | ✅ | **Excellent** — peer-reviewed medical SLM; MedQA/USMLE-style; same size class as Internist | `dmis-lab/meerkat-7b-v1.0` |
| 2 | Meerkat-8B | 8B | mid–late 2024 | ~5–7 GB | ✅ | **Excellent** — stronger Meerkat; Llama-3-8B base; good Retrieval peer | `dmis-lab/llama-3-meerkat-8b-v1.0` |
| 3 | MedGemma-1.5-4B-it | 4B | Jan 2026 | ~3–5 GB | ✅ | **Excellent** — current Google medical; best upgrade path from MedGemma-4B | Gated; multimodal capable |
| 4 | MedGemma-4B-it | 4B | May 2025 | ~3–5 GB | ✅ | **Excellent** — already in your faithfulness / accuracy tables | Keep for paper continuity |
| 5 | InternistAI base-7b-v0.2 | 7B | 2024 (JAMIA) | ~4–6 GB | ✅ | **Excellent** — already in headline 5 | Medical SLM |
| 6 | MediPhi-Instruct | ~3.8B | 2025 | ~2.5–4 GB | ✅ | **Excellent** — lightest strong clinical SLM in your set; L4/T4 reproducible | MIT; energy-friendly |
| 7 | BioMistral-7B-DARE | 7B | Feb 2024 | ~4–6 GB | ✅ | **Strong** — open medical baseline; good literature comparator | Fully open merge |
| 8 | Llama-3.1-8B-Instruct | 8B | Jul 2024 | ~5–8 GB | ✅ | **Excellent** — your general LLM / faithfulness contrast | Peak VRAM ~9 GB in your runs |
| 9 | Mistral-7B-Instruct-v0.3 | 7B | 2024 | ~4–6 GB | ✅ | **Excellent** — general LLM baseline; large PubMedQA Retrieval gain in your data | Fast 7B generalist |

---

## Tier B — Strong open medical peers (expand evaluation)

| # | Model | Params | Released | 4-bit VRAM | T4 15GB | Fit for your work | Notes |
|---|-------|--------|----------|------------|---------|-------------------|-------|
| 10 | Qwen2.5-Aloe-Beta-7B | 7B | late 2024 | ~4–6 GB | ✅ | **Strong** — healthcare LLM; RAG-oriented claims align with your Retrieval arm | HPAI-BSC |
| 11 | Llama-3.1-Aloe-Beta-8B | 8B | late 2024 | ~5–8 GB | ✅ | **Strong** — same recipe on Llama-3.1; fair vs your Llama baseline | |
| 12 | Med42-v2 (Llama3.1-8B) | 8B | Aug 2024 | ~5–8 GB | ✅ | **Strong** — clinical instruct suite; MedQA/PubMedQA peer | Prefer 3.1-8B variant |
| 13 | MedFound-7B | 7B | 2025 (*Nat Med*) | ~4–6 GB | ✅ | **Good** — diagnosis-assistance LM; check research-only license | Not always drop-in chat |
| 14 | Tanit-Med-8B | 8B | 2025–2026 | ~5–8 GB | ✅ | **Good** — recent open 8B medical leaderboard claims | Verify harness match |
| 15 | Apertus-8B-MeditronFO | 8B | 2025–2026 | ~5–8 GB | ✅ | **Good** — fully open Meditron-line; transparency story fits Green AI | Open weights+data+recipe |
| 16 | OpenBioLLM-8B | 8B | Apr–May 2024 | ~5–8 GB | ✅ | **Fair** — popular biomedical Llama-3-8B; weaker formal paper | `aaditya/Llama3-OpenBioLLM-8B` |
| 17 | BioMistral-7B (base) | 7B | Feb 2024 | ~4–6 GB | ✅ | **Good** — ablation vs DARE merge | ACL 2024 |
| 18 | Meditron-7B | 7B | Nov 2023 | ~4–6 GB | ✅ | **Fair (legacy)** — standard citation baseline; older than Meerkat/MedGemma | `epfl-llm/meditron-7b` |
| 19 | AFM-4.5B-OpenMed | 4.5B | 2025 | ~3–4 GB | ✅ | **Fair** — edge-friendly; weak MedQA reporting for your tables | Community finetune |
| 20 | HuatuoGPT-o1-8B | 8B | 2024–2025 | ~5–8 GB | ✅ | **Good** — medical reasoning / CoT style; useful Retrieval peer | |

---

## Tier C — Multimodal medical (only if you add image tasks)

| # | Model | Params | Released | 4-bit VRAM | T4 15GB | Fit for your work | Notes |
|---|-------|--------|----------|------------|---------|-------------------|-------|
| 21 | Hulu-Med-7B | 7B | Oct 2025 | ~6–10 GB* | ⚠️ | **Weak for current paper** — VLM; overkill for text-only MedQA/PubMedQA | Extra VRAM if vision loaded |
| 22 | Hulu-Med-4B | 4B | Nov 2025 | ~4–7 GB* | ✅/⚠️ | **Weak for current paper** — lighter VLM sibling | Text-only subset possible |
| 23 | Lingshu-7B | 7B | 2025 | ~6–10 GB* | ⚠️ | **Weak for current paper** — medical VLM baseline | Same caveat as Hulu |
| 24 | HuatuoGPT-V-7B | 7B | 2024 | ~6–10 GB* | ⚠️ | **Weak for current paper** — vision-language medical | Keep off headline text tables |

\*Vision tower + image tokens raise memory beyond plain text 4-bit estimates.

---

## Tier D — Legacy / secondary comparators

| # | Model | Params | Released | 4-bit VRAM | T4 15GB | Fit for your work | Notes |
|---|-------|--------|----------|------------|---------|-------------------|-------|
| 25 | PMC-LLaMA-7B | 7B | 2023 | ~4–6 GB | ✅ | **Poor (outdated)** — Llama-1 era; use only as historical baseline | Prefer Meditron/BioMistral |
| 26 | BioMedLM 2.7B | 2.7B | Dec 2022 | ~2 GB | ✅ | **Poor for drop-in QA** — not instruct-tuned; needs task FT | Fastest; wrong interface for your harness |
| 27 | Apollo-2-7B | 7B | 2024 | ~4–6 GB | ✅ | **Optional** — multilingual medical; only if you need non-English | |
| 28 | Hippo-7B (Hippocrates) | 7B | 2023–2024 | ~4–6 GB | ✅ | **Optional** — transparent medical framework / checkpoints | |
| 29 | MedReason-8B | 8B | 2025 | ~5–8 GB | ✅ | **Optional** — reasoning-oriented medical 8B | |
| 30 | Gemma-2-9B-it | 9B | Jun 2024 | ~6–9 GB | ⚠️ | **Fair** — general baseline already in `finding/`; tight with Retrieval prompts | Prefer 8B Llama for headroom |

---

## Dropped (do not treat as a model)

| Name | Why |
|------|-----|
| Med-R² (7B) | Framework (retrieval + EBM reasoning), **not** a HF 7B checkpoint |

---

## Recommended subset for *your* T4 + Retrieval study

**Must-run / already aligned:** MedGemma-4B (or 1.5), MediPhi, Internist-7B, Llama-3.1-8B, Mistral-7B  

**Best next additions on T4:** Meerkat-7B, Meerkat-8B, BioMistral-7B-DARE, Aloe-Beta-7B, Meditron-7B  

**Skip for main tables:** Hulu / Lingshu / HuatuoGPT-V (unless multimodal), BioMedLM, PMC-LLaMA, Med-R²  

---

## Quick hardware rules (your setup)

1. Prefer **≤8B + 4-bit** on T4 15 GB; leave ~4–6 GB free for activations, FAISS host RAM is separate.
2. Retrieval prompts (top-k passages) increase **KV cache** — if OOM, cut `max_new_tokens` / context, not model size first.
3. Your measured peaks (~5 GB SLM, ~9 GB Llama-8B) match this shortlist’s ✅ rows.
4. Droplet **8 GB CPU RAM** ≠ T4 VRAM; CPU GGUF can run 7B slowly; GPU T4 is the right target for your paper energy tables.

*Release months are approximate from HF cards / papers / official blogs (verified Aug 2026). Re-check gated licenses (Gemma/MedGemma, Llama) before redistribution.*
