# Autoresearch Program — Phase 1: Leakage-Free 50k Corpus & Benchmark Integrity

## Objective
Eliminate all benchmark data leakage and sample-size inconsistencies flagged in ICCIT 2026 Paper #460 reviews, and produce a verified, leakage-free **50,000-chunk** biomedical RAG corpus + Kaggle execution bundle for the **15 models × 7 datasets** study.

## Scope
- **Mutable files:**
  - `GreenPaper_Kaggle_Benchmarks/build_external_corpus.py`
  - `GreenPaper_Kaggle_Benchmarks/build_all_rag_indexes.py`
- **Immutable harness & evaluation files:**
  - `GreenPaper_Kaggle_Benchmarks/eval_benchmarks.py`
  - `GreenPaper_Kaggle_Benchmarks/rag_retrieval.py`
  - `GreenPaper_Kaggle_Benchmarks/run_vast_l4_benchmarks.py`
  - `GreenPaper_Kaggle_Benchmarks/measurement_config.py`
- **Untracked artifacts (excluded via `.git/info/exclude`):**
  - `results.tsv`, `run.log`

## Evaluation & Verification Contract
1. **Command (CPU-verified locally, output redirected):**
   `python GreenPaper_Kaggle_Benchmarks/verify_50k_phase1.py > run.log 2>&1`
2. **Primary metric:** `leakage_free_chunks` (maximize, target `>= 50000`)
3. **Secondary guardrail:** `leakage_hits` (must equal `0` — zero overlap with `PubMedQA` pubids, `MedQuAD` held-out test set, or benchmark context fingerprints)
4. **Kaggle Handoff:** Once `leakage_free_chunks >= 50000` and `leakage_hits == 0` pass locally, package the updated scripts/manifest for Kaggle T4 GPU execution (`15 models × 7 datasets`).

## Ratchet & Simplicity Rules
- Commit candidate edits to `autoresearch/phase1-50k` before running verification.
- Keep commits only when `leakage_hits == 0` and `leakage_free_chunks` improves or reaches target cleanly.
- Immediately `git reset --hard HEAD~1` on regressions or unrecovered crashes, and log every trial (`keep`, `discard`, `crash`) to `results.tsv`.
