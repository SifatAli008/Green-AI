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

Decontamination against the 500-question MedQuAD holdout uses 8-gram shingle overlap removal (`GreenPaper_Kaggle_Benchmarks/decontaminate.py`); output `chunks_paper_50k_decontam.jsonl`. After decontamination, 0 of 500 holdout answers share 4+ consecutive 8-grams with the corpus.

## Provenance and licensing metadata

Every chunk in the cleaned corpus carries these fields for Trustworthy NLP reporting:

- `content_type`: `abstract` (PubMed abstract), `guideline` (institutional guideline), `crowdsourced_summary` (WikiDoc), `textbook` (textbook/review), or `faq` (MedQuAD Q&A).
- `license`: per-source reuse terms (e.g. `Public Domain (PubMed/NCBI)`, `CC-BY-SA 3.0 (WikiDoc)`, `CC-BY 4.0 (MedQuAD / NIH)`).
- `source_url`: best-effort link to the original source (PubMed, CDC, NICE, WHO, WikiDoc, MedlinePlus).

Stratum B non-clinical outliers (e.g. state fossils, physics laws, AI topics) are filtered out via a denylist and logged as `non_clinical_outlier` in `excluded_log.jsonl`.

## Stratum composition (content type)

| content_type | chunks |
|---|---|
| abstract | 58,754 |
| faq | 6,829 |
| crowdsourced_summary | 5,177 |
| textbook | 4,489 |
| guideline | 1,525 |

## Excluded-source gate

Every candidate source must pass all six questions before inclusion:
1. Does it help answer the research question?
2. Is it authoritative and verifiable (author + date)?
3. Is the license clear for reuse and redistribution?
4. Does it add something new beyond existing MedQuAD?
5. Is it clean enough to use (no boilerplate, broken text)?
6. Could it cause harm if a model gets it wrong?

Anything that fails is recorded in the excluded log with a reason.
