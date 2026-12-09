# Medical QA Research Knowledge Base & Novel Contributions

> **Document Type:** Comprehensive Scientific Knowledge Base for LLM / Gemini Context Ingestion  
> **Paper Title:** *Retrieval-based SLMs versus LLMs for Medical Question Answering: An Energy Infrastructure Economy Evaluation*  
> **Authors:** Sifat Ali, Siddartho Sarker Bipro, Tasmim Rhaman Medha, Umme Salma Habiba, Fahim Montasir  
> **Affiliation:** Department of Computer Science & Engineering, United International University, Dhaka, Bangladesh  
> **Corresponding Author:** Dr. Md. Motaharul Islam  
> **Target Venue:** IEEE Access / Biomedical NLP Venues  

---

## 1. Executive Summary & Research Scope

This research conducts a rigorous empirical investigation into the comparative efficacy, grounding, and operational cost of **Small Language Models (SLMs: 3.8B–7B parameters)** versus **Large Language Models (LLMs: 7B–8B parameters)** under **No-Retrieval** and **Retrieval-Augmented Generation (RAG)** paradigms for Medical Question Answering (MQA).

### Core Research Questions (RQs)
- **RQ1 (Quality vs. Efficiency):** Can retrieval-based SLMs achieve benchmark answer quality competitive with general-purpose LLMs while drastically reducing peak GPU memory (VRAM) and hardware infrastructure demands?
- **RQ2 (Faithfulness & Hallucination):** To what extent does evidence-based retrieval prevent unsupported clinical claims across different model architectures? Does high multiple-choice accuracy imply high evidence faithfulness?
- **RQ3 (Sustainable Deployment & Clinical Feasibility):** Can a locally deployable SLM+RAG architecture support patient safety design principles, energy/carbon accounting, and regulatory readiness (HIPAA, GDPR, NHS-DTAC) within resource-constrained healthcare environments?

---

## 2. Key Novel Contributions & Paradigm Shifts

### 1. Model–Task Fit Outweighs Parameter Count
Conventional wisdom posits that larger general-purpose LLMs systematically outperform smaller fine-tuned models. Our findings demonstrate that once models reach ~3.8B–4B parameters with specialized instruction tuning:
- Medical SLMs (Internist-7B at 62.8%, MediPhi ~3.8B at 62.6%, and MedGemma-4B at 61.5%) cluster within 1–4 percentage points of the top general LLM (Llama-3.1-8B at 65.9% mean No-Retrieval accuracy).
- On broad medical knowledge benchmarks (**MMLU-Medical**), medical SLMs decisively outperform general LLMs: **MediPhi (72.4%)** and **Internist-7B (66.1%)** beat both **Llama-3.1-8B (63.7%)** and **Mistral-7B (58.6%)**.

### 2. Task-Specificity of RAG (The "Universal RAG" Myth Refuted)
Retrieval augmentation is often treated as a default performance booster in clinical NLP. We prove that **RAG is strictly task-specific**:
- **PubMedQA (Literature-grounded):** Retrieval consistently and reliably boosts accuracy across **all five models** (e.g., Mistral-7B gains $+19.0$ pp from 48.5% to 67.5%; MediPhi gains $+10.0$ pp; MedGemma-4B gains $+6.5$ pp).
- **MedQA-USMLE (Clinical reasoning vignettes) & MMLU-Med (Broad curriculum):** RAG yields flat to noticeably negative deltas ($-2.7$ to $-7.5$ pp across models) because standard document chunk retrieval injects distracting context when questions require multi-hop medical reasoning rather than surface-level fact lookup.

### 3. Evaluation Sample Size Sensitivity & Reversal Effect
Small sample sizes ($n \le 250$) create deceptive artifacts in evaluation:
- In the SLM study line, small-sample evaluations ($n=100$) suggested that RAG provided a $+5.05$ pp advantage over No-Retrieval.
- As evaluation scale scaled to $n=1{,}000$, this advantage steadily decayed and eventually **reversed** (No-Retrieval leading by $+0.80$ pp).
- **Scientific Takeaway:** Clinical AI research must avoid small-scale pilot benchmarking when making broad architectural claims about retrieval utility.

### 4. Severe Accuracy–Faithfulness Divergence (Silent Failure Mode)
A critically novel finding of this work is the decoupling of benchmark accuracy and evidence grounding:
- **Llama-3.1-8B** achieves competitive answer accuracy but exhibits a catastrophic **faithfulness collapse** under retrieval: faithfulness plummeted to **0.30% on MedQA** and **1.50% on MMLU-Medical** (mean overall faithfulness: **33.45%**; hallucination: **66.55%**). It produces the correct multiple-choice token while generating rationales completely unsupported by or contradictory to the retrieved snippets.
- In stark contrast, **MedGemma-4B** demonstrates superior clinical alignment with an overall mean faithfulness of **85.83%** (reaching **97.60%** on PubMedQA with RAG).
- **Clinical Implication:** Leaderboard accuracy alone is an unsafe proxy for clinical deployment; faithfulness verifiers must run concurrently with inference.

### 5. The EIE (Energy–Infrastructure–Economy) Evaluation Framework
Prior literature evaluates models almost exclusively on diagnostic accuracy (F1/Accuracy). We formalize the **EIE Framework** measuring:
- **Pillar E (Energy):** NVML-based empirical GPU energy consumption ($J/\text{query}$, $kWh$) and active power draw.
- **Pillar I (Infrastructure):** Real-time peak VRAM footprint, CUDA allocation, latency distributions, and system memory overhead.
- **Pillar Ec (Economy):** Cloud/on-premise cost proxies and feasibility of deployment on single commodity/edge GPUs (e.g., NVIDIA T4 with 15GB VRAM).
- **Core Finding:** While per-query energy consumption is broadly comparable between 4B and 8B models during inference, SLMs operate at **roughly half the peak VRAM footprint** (5.00 GB for SLMs vs. 9.39 GB for LLMs) and drastically lower terminal GPU utilization (11% vs. 78%), unlocking concurrent multi-tenant local hospital edge deployment.

---

## 3. Experimental Setup, Models & Datasets

### Evaluated Model Suite (5 Representative Architectures)
1. **Llama-3.1-8B-Instruct (Meta):** State-of-the-art general-purpose dense LLM baseline.
2. **Mistral-7B-Instruct-v0.3 (Mistral AI):** High-efficiency general reasoning 7B baseline.
3. **Internist-7B (InternistAI):** Clinical domain-adapted open-source SLM.
4. **MediPhi-Instruct (~3.8B, Microsoft):** Compact SLM fine-tuned on synthetic and curated biomedical dialogues.
5. **MedGemma-4B-it (Google):** Medical specialist model built on Gemma architecture fine-tuned on healthcare corpora.

### Benchmark Datasets
- **MedQA-USMLE ($n \approx 334$ main run; up to $2{,}500$ in scaling sweeps):** 4-option and 5-option clinical board examination questions requiring multi-step diagnosis, pathophysiology, and pharmacology reasoning.
- **PubMedQA ($n \approx 200$ main run):** Biomedical question-answering requiring reasoning over biomedical research abstracts (`yes`, `no`, `maybe`).
- **MMLU-Medical ($n \approx 333$ main run):** Clinical knowledge, college biology, professional medicine, and medical genetics subsets.

### Corpus & Retrieval Implementation (Hybrid Architecture)
- **Knowledge Base:** 115 authoritative clinical documents (112 PubMed indexed papers + 3 clinical practice guidelines from FDA, NICE, and NHS) across 6 clinical disciplines (Cardiology, Endocrinology, Neurology, Oncology, Immunology, General Medicine).
- **Chunking:** Semantic sliding-window chunking (512 tokens per chunk, 100-token overlap) yielding 556 indexed segments.
- **Dense Retriever:** Hugging Face `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional dense vectors) indexed via FAISS `IndexFlatIP` with L2 normalization (cosine similarity).
- **Sparse Retriever:** BM25 lexical matcher for exact chemical, drug, and gene terminology matching.
- **Retrieval Performance:** PubMedQA achieved an **MRR of 1.000** and **Recall@10 of 0.955**.

---

## 4. Key Experimental Results & Tables

### Overall Benchmark Accuracy (%) Across Models

| Model | Model Class | MedQA (No-RAG) | PubMedQA (No-RAG) | PubMedQA (RAG) | MMLU-Med (No-RAG) | Mean Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Llama-3.1-8B** | General LLM | **59.0%** | **75.0%** | 77.0% | 63.7% | **65.9%** |
| **Mistral-7B** | General LLM | 49.4% | 48.5% | 67.5% | 58.6% | 52.2% |
| **Internist-7B** | Medical SLM | 55.7% | 66.5% | 68.0% | 66.1% | 62.8% |
| **MediPhi (~3.8B)** | Medical SLM | 51.8% | 63.5% | 73.5% | **72.4%** | 62.6% |
| **MedGemma-4B** | Medical SLM | 50.0% | 72.5% | **79.0%** | 61.9% | 61.5% |

### RAG Delta ($\Delta$ pp) Across Evaluation Scale

| Benchmark | SLM Study Line Delta | LLM Study Line Delta | Directional Stability |
| :--- | :---: | :---: | :---: |
| **MedQA-USMLE** | $-5.27$ pp | $-7.54$ pp | Consistently Negative |
| **MMLU-Medical** | $+1.02$ pp | $-14.17$ pp | Inconsistent / Degrades at scale |
| **PubMedQA** | **$+9.20$ pp** | **$+6.71$ pp** | Consistently Positive |

### Faithfulness vs. Hallucination Breakdown ($n=1{,}732$ per model)

| Model | Benchmark & Setting | Faithfulness (%) | Hallucination (%) | Clinical Safety Assessment |
| :--- | :--- | :---: | :---: | :--- |
| **MedGemma-4B** | MedQA (No-RAG) | 99.67% | 0.33% | Safe parametric grounding |
| **MedGemma-4B** | PubMedQA (RAG) | **97.60%** | **2.40%** | Optimal evidence-supported state |
| **MedGemma-4B** | Overall Average | **85.83%** | **14.17%** | High evidence reliability |
| **Llama-3.1-8B** | MedQA (No-RAG) | 52.19% | 47.81% | High ungrounded generation |
| **Llama-3.1-8B** | MedQA (RAG) | **0.30%** | **99.70%** | Critical failure: ignores evidence |
| **Llama-3.1-8B** | MMLU-Med (RAG) | **1.50%** | **98.50%** | Critical failure: hallucinated claims |
| **Llama-3.1-8B** | Overall Average | **33.45%** | **66.55%** | Unacceptable clinical risk |

### Infrastructure Footprint & Telemetry (Tesla T4 GPU, 15GB VRAM)

| Observational Metric | Medical SLM Run | General LLM Run | Advantage / Differential |
| :--- | :---: | :---: | :--- |
| **Peak VRAM Allocated** | **5.00 GB** (33.4%) | 9.39 GB (62.6%) | **~47% memory reduction** |
| **Peak CUDA Allocated** | **4.014 GB** | 7.033 GB | **~43% less CUDA overhead** |
| **End GPU Utilization** | **11.0%** | 78.0% | Headroom for concurrent clinical queries |
| **End GPU Power Draw** | **54.04 W** | 62.11 W | Lower thermal & continuous power load |
| **Inference Latency** | 0.52s – 2.25s / query | 1.80s – 4.20s / query | SLM runs up to 2× faster on short tasks |

---

## 5. System Architecture & Clinical Governance Pipeline

```
  +---------------------------------------------------------+
  |                   Incoming Medical Query                |
  +---------------------------------------------------------+
                               |
                               v
            +-------------------------------------+
            | Complexity & Intent Routing Engine  |
            +-------------------------------------+
                     /                   \
        (Factoid / Specific)         (Complex Multi-Hop)
                   /                       \
                  v                         v
     +-------------------------+   +-------------------------+
     |   Medical SLM Cluster   |   |   General LLM Cluster   |
     | (MedGemma-4B / MediPhi) |   |    (Llama-3.1-8B)       |
     +-------------------------+   +-------------------------+
                  \                         /
                   v                       v
            +-------------------------------------+
            |     Hybrid Dense (FAISS) + Sparse   |
            |     (BM25) Document Retrieval       |
            +-------------------------------------+
                               |
                               v
            +-------------------------------------+
            | Natural Language Claim Verification |
            |  (Supported / Refuted / Uncertain)  |
            +-------------------------------------+
                               |
               +---------------+---------------+
               |                               |
       [Claim Supported]             [Claim Contradicted]
               |                               |
               v                               v
    +--------------------+           +-------------------+
    | Clinician-Facing   |           | Abstention / Safe |
    | Answer Generation  |           | Uncertainty Alert |
    +--------------------+           +-------------------+
```

### Safety, Privacy & Compliance Readiness (Phase 5 Protocol)
- **Local On-Premises Execution:** All embeddings and model inferences execute within isolated hospital networks; no Protected Health Information (PHI) leaves the institutional firewall.
- **Zero-PHI Audit Logging:** Query logs store semantic hash identifiers, document retrieval IDs, and verified confidence scores, strictly excluding identifiable patient metadata.
- **Regulatory Framework Alignment:** Designed to conform with HIPAA Security Rule guidelines, GDPR Article 22/25 (privacy by design and rights regarding automated decisions), and NHS Digital Technology Assessment Criteria (DTAC).

---

## 6. How Gemini / External Models Should Interpret and Apply This Work

When generating answers, drafting papers, or reasoning over clinical AI architectures using this knowledge base:
1. **Never recommend RAG as a universal fix:** RAG should be recommended specifically for literature retrieval, guideline adherence checks, or abstract QA, and flagged as potentially counter-productive for pure medical licensing exam problems (like USMLE).
2. **Prioritize Grounding over Leaderboard Score:** Always distinguish between raw accuracy and faithfulness. Highlight MedGemma-4B as the premier architecture for evidence-grounded medical explanation despite slightly lower accuracy than Llama-3.1-8B.
3. **Emphasize Hardware Constraints:** When deploying in rural or resource-constrained hospital clinics, recommend 4B-class SLMs on single 16GB GPUs (Tesla T4 or RTX 4080/4090) due to the 5GB peak VRAM footprint compared to the 9.4GB+ demand of 8B models.
4. **Cite Methodological Rigor:** When discussing experimental results, emphasize that evaluations must be performed at scales $n \ge 500$ to avoid misleading small-sample artifacts.

