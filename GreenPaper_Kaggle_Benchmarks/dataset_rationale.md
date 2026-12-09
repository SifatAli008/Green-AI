# Dataset rationale — draft answers

## 1. Why this domain (medical) and not another?

Medical information is high-stakes: a wrong or hallucinated answer can harm a patient. That makes medical text a strong testbed for trustworthy NLP, because failures are measurable and meaningful. We already have an evaluation harness (MedQA, PubMedQA, MMLU-Medical) and a faithfulness metric, so the domain is also practical to study.

## 2. Why these sources and not others?

We use authoritative public-health sources (NIH, NCI, CDC, NICE, NHS, WHO, FDA) and PubMed abstracts because they are verifiable (named authoring body and publication date), carry clear open licenses, and provide a trusted ground truth. We exclude sources that are unverifiable, license-unclear, redundant with MedQuAD, boilerplate-heavy, or potentially harmful if a model misreads them.

## 3. What can someone do with this corpus that they cannot do with MedQuAD?

MedQuAD is a Q&A dataset. This corpus adds: (a) a cleaned, chunked, retrieval-ready passage collection aligned to the Q&A pairs; (b) stratified sources (PubMed, guidelines, textbooks, NIH, pharmacology) so retrieval can be evaluated per domain; (c) a labeled holdout of 500 MedQuAD questions for retrieval evaluation; (d) faithfulness and energy (EIE) evaluation hooks. It supports testing hallucination, safety, and faithfulness of LLMs, not just answer accuracy.
