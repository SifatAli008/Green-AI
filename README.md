# Green Paper — Medical RAG Corpus and Evaluation

## One-sentence statement (corpus inclusion gate)

> "We include this data because authoritative medical passages are needed to test whether retrieval-based small language models stay faithful to sources and avoid hallucination in trustworthy NLP, and this data is the best choice because it comes from verifiable public-health authorities (NIH, NCI, CDC, NICE, NHS, WHO, FDA) and PubMed abstracts with clear provenance and open licenses."

## Corpus sources

| Source | Stratum | Origin | License / reuse |
|---|---|---|---|
| PubMed abstracts (slinusc/PubMedAbstractsSubset) | A, B, C, E | PubMed / NLM | Public domain (US government work); open reuse with attribution |
| Clinical guidelines (FDA, NICE, NHS, CDC, WHO, NIH, MedlinePlus) | B | Public health agencies | Public domain / open government content |
| Medical textbooks (wikidoc-hosted drug labels and references) | C | wikidoc | CC-BY-SA 3.0 (wikidoc), except Board Review content (all rights reserved) |
| MedQuAD (NIH health information) | D | NIH Q&A | Public domain (US government work) |
| PubMed pharmacology abstracts | E | PubMed / NLM | Public domain |

## Cleaning

See `GreenPaper_Kaggle_Benchmarks/clean_corpus.py`. Output: `GreenPaper_Kaggle_Benchmarks/kaggle_working/scale50k_v6_out/rag_index_50k_cleaned/`. Excluded items are logged in `excluded_log.jsonl` with a reason.

## Excluded-source gate

Every candidate source must pass all six questions before inclusion:
1. Does it help answer the research question?
2. Is it authoritative and verifiable (author + date)?
3. Is the license clear for reuse and redistribution?
4. Does it add something new beyond existing MedQuAD?
5. Is it clean enough to use (no boilerplate, broken text)?
6. Could it cause harm if a model gets it wrong?

Anything that fails is recorded in the excluded log with a reason.
