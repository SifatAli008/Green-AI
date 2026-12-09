# Review notes

Workshop paper: *Retrieval vs No-Retrieval for Medical LLMs and SLMs under One Biomedical Corpus* (DocInsights).

All three reviews score the paper **4: Ok but not good enough (rejection)**. Confidence is 4 on each review. No reviewer reported using generative AI.

| Reviewer | Rating | Soundness |
|---|---|---|
| hvJx | 4 | 2.5 (between poor and acceptable) |
| fwhf | 4 | 2 (poor) |
| uaJN | 4 | 2.5 (between poor and acceptable) |

## What the reviews accept

- The comparison is controlled: one corpus, the same prompts, 4-bit quantization, and both No-Retrieval and Retrieval for every model.
- Accuracy, faithfulness, retrieval quality, latency, peak memory, and energy are reported together.
- The faithfulness gap is the result they found useful: MedGemma 4B at 85.8% versus Llama 3.1 8B at 33.5%, at similar accuracy.
- The deployment notes (memory, latency, when to turn retrieval on) are useful to people running medical QA on one GPU.

## Shared reasons for rejection

1. **The main claim is built into the corpus.** The index is built from PubMedQA-linked abstracts, then the paper reports that retrieval helps PubMedQA and not MedQA or MMLU Medical. That shows retrieval helps when the answer is already in the index. Alignment was never changed: there is one corpus, and it matches only one benchmark. Suggested fix from hvJx: remove the gold abstracts and measure again, or add material that MedQA needs.
2. **The names LLM and SLM are misleading.** All five models are about 4B to 8B. "LLM" means a general model and "SLM" means a medically tuned model. Size and medical training are mixed, so a difference cannot be attributed to size alone.
3. **Faithfulness is under-specified.** An automatic judge is used, scored in depth for only MedGemma 4B and Llama 3.1 8B. The judge model is not named, there is no human check, and No-Retrieval versus Retrieval scoring is not shown to be comparable.
4. **The retrieval setup is fixed.** Top-k is 3. There is no dense-only, BM25-only, other k, or reranker comparison, and no confidence intervals or significance tests. Retrieval quality uses n=33.
5. **Workshop fit is weak (hvJx).** DocInsights is about layout, tables, figures, and page structure. This paper is plain-text retrieval over abstracts.

## Error called out by uaJN

Table of retrieval quality reports **MRR = 1.000** and **R@1 = 0.621** on the same PubMedQA subset. Those two numbers cannot both be true if they use the same gold documents and the same ranking. MRR of 1.000 means the gold document is rank 1 on every item. R@1 of 0.621 means it is rank 1 on about 62% of items. Recalculate MRR from the same ranked lists used for Recall@k, and replace 1.000.

## Reviewer hvJx

Careful evaluation, but methodological weaknesses and limited relevance to the workshop.

Strengths: matched protocol; joint accuracy, retrieval quality, faithfulness, and efficiency; practical on-prem takeaways.

Weaknesses: corpus–task alignment is confounded with which benchmark is used; small scale (115 documents / 556 chunks) and no significance tests; faithfulness judge is thin; method is standard RAG; plain-text chunks do not match a document-understanding workshop.

hvJx says that, with a corpus-coverage ablation and basic statistics, this would be a solid short paper.

## Reviewer fwhf

The controlled comparison is a fair setup, but the contribution is limited.

Weaknesses: standard dense + BM25 retrieval; results are what general RAG work already shows; LLM/SLM naming should be revised; one retrieval configuration and one k, so the findings are observations under that setup only.

## Reviewer uaJN

A useful controlled evaluation, but corpus–task alignment and faithfulness need stronger support.

Weaknesses: PubMedQA gains may come from how the corpus was built; MRR and R@1 in the retrieval table look inconsistent; the automatic judge is not described well enough for the claims that depend on it; medical versus general comparison mixes size with specialization.

## If this is revised

- Call the models **general** and **medical**, not LLM and SLM.
- Do not claim corpus–task alignment unless coverage is changed (gold abstracts removed, or MedQA material added) and the PubMedQA delta is reported again.
- Fix the MRR number.
- Name the faithfulness judge and say how both retrieval settings are scored. Add a small human check if possible.
- State that k=3 and this hybrid retriever are fixed, or add BM25-only, dense-only, and one other k.
- Send a revision to a medical QA or RAG venue. This study is not a layout or page-structure paper.

## ARR area fit

Scores are a fit judgment against the official ARR keyword list (https://aclrollingreview.org/areas), not an ARR decision. A point is counted when that part of this paper is named in the area keywords. Five parts: medical QA tasks, medical versus general models, retrieval on/off, 4-bit efficiency, matched evaluation protocol.

| Rank | Area | Score | What matches |
|---|---|---|---|
| 1 | Clinical and Biomedical Applications | 92 | Biomedical QA and clinical language models are listed keywords. MedQA, PubMedQA, MMLU Medical, and the medical models sit in this area. Retrieval and GPU cost are supporting results. |
| 2 | Question Answering | 84 | Keywords include biomedical QA and RAG for QA. The on/off retrieval accuracy comparison belongs here. Efficiency is outside this area. |
| 3 | Information Retrieval and Text Mining | 68 | Keywords include dense retrieval and retrieval for RAG. MiniLM, BM25, k=3, MRR, and Recall fit. The paper does not introduce a new retriever, and k is fixed. |
| 4 | Efficient Methods for NLP | 55 | Keywords include quantization and NLP in resource-constrained settings. The 4-bit T4 runs, peak memory, latency, and energy fit. Most of the paper is accuracy, not a compression method. |
| 5 | Resources and Evaluation | 48 | Keywords include benchmarking, evaluation, and reproducibility. The matched protocol fits. This paper does not release a new dataset or metric. |

Select **Clinical and Biomedical Applications** as the area. Use **Question Answering** only if the form asks for a second area. Do not choose a multimodal or document-layout area.

## Revision status

- **Phase 1 (done):** general vs medical naming; no alignment claim; binary MRR/Recall fixed; Qwen2.5-7B-Instruct named for two models; fixed k=3 hybrid stated; not safe for patient use.
- **CIs (done):** PubMedQA Retrieval deltas have unpaired bootstrap 95% CIs from `finding/*_results.json` (matches the accuracy table). Script: `GreenPaper_Kaggle_Benchmarks/compute_paper_cis.py`. The combined predictions CSV does not contain the five paper models, so McNemar is unavailable.
- **Appendix naming (done):** leftover LLM/SLM size-contrast wording removed from the related-work map.
- **Still open:** coverage ablation (rebuild index without PubMedQA abstracts and rerun). That needs new GPU runs and is not claimed as done.
