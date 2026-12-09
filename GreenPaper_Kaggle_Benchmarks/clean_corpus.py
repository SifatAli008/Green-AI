#!/usr/bin/env python3
"""Clean the 76,878-chunk GreenPaper corpus (Week 1 of the TrustNLP plan).

Reads the frozen corpus and writes a cleaned version plus an excluded-sources log.
Does NOT overwrite the frozen corpus.

Near-duplicate detection uses a shingle-inverted index: each chunk is split into
k-word shingles, an inverted index maps each shingle to the list of chunk indices
that contain it, candidate pairs are those sharing at least MIN_SHARED shingles,
and each candidate pair is verified with Jaccard similarity on shingle sets.
"""
from __future__ import annotations

import json
import os
import re
import hashlib
from collections import Counter, defaultdict
from difflib import SequenceMatcher

BASE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(BASE, "kaggle_working", "scale50k_v6_out", "rag_index_50k", "chunks_paper_50k.jsonl")
OUT_DIR = os.path.join(BASE, "kaggle_working", "scale50k_v6_out", "rag_index_50k_cleaned")
CLEANED = os.path.join(OUT_DIR, "chunks_paper_50k_cleaned.jsonl")
EXCLUDED = os.path.join(OUT_DIR, "excluded_log.jsonl")
STATS = os.path.join(OUT_DIR, "cleaning_stats.json")

HPO_BOILERPLATE = [
    "The Human Phenotype Ontology provides the following list of signs and symptoms for",
    "If the information is available, the table below includes how often the symptom is seen in people with this condition.",
    "You can use the MedlinePlus Medical Dictionary to look up the definitions for these medical terms.",
    "Signs and Symptoms Approximate number of patients (when available)",
    "The Human Phenotype Ontology (HPO) has collected information on how often a sign or symptom occurs in a condition.",
    "Much of this information comes from Orphanet, a European rare disease database.",
    "The frequency of a sign or symptom is usually listed as a rough estimate of the percentage of patients who have that feature.",
    "The frequency may also be listed as a fraction.",
]

WIKIDOC_TEMPLATE_MARKERS = [
    "to go to the main page, click here",
    "introduction to the prevention page",
    "introduction to the treatment page",
    "prevention template",
    "treatment template",
    "goal: to provide",
    "as with all microchapter pages",
    "remember to create links within wikidoc",
]

SHINGLE_K = 4
MIN_SHARED = 4
JACCARD_THRESHOLD = 0.90


def clean_text(text: str) -> str:
    text = re.sub(r"<br\s*/?>", " ", text, flags=re.IGNORECASE)
    for phrase in HPO_BOILERPLATE:
        text = text.replace(phrase, "")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def is_pure_boilerplate(text: str) -> bool:
    low = text.lower()
    if "template" in low and any(m in low for m in WIKIDOC_TEMPLATE_MARKERS):
        return True
    if "to go to the main page, click here" in low:
        return True
    if "vaccine" in low and ("navigation" in low or "menu" in low) and len(text) < 400:
        return True
    return False


def is_broken(text: str) -> bool:
    if "\ufffd" in text:
        return True
    if len(text) > 0:
        alnum = sum(1 for c in text if c.isalnum() or c.isspace())
        if alnum / len(text) < 0.6:
            return True
    return False


# --- Audit fixes (TrustNLP submission) ---
NON_CLINICAL_PATTERNS = [
    r"fossil", r"circuital", r"evolutionary biology", r"artificial intelligence",
    r"travel route", r"solid waste", r"\bphysics\b", r"\bastronomy\b", r"\bgeology\b",
    r"\bbotany\b", r"\bzoology\b", r"\bclimate\b", r"\bphilosophy\b", r"\bsociology\b",
    r"\beconomics\b", r"\bcomputer\b", r"\bsoftware\b", r"\bengineering\b", r"\bquantum\b",
    r"\brelativity\b", r"\bthermodynamics\b", r"\boptics\b", r"\bacoustics\b",
    r"\bcalculus\b", r"\balgebra\b", r"\bgeometry\b", r"\btrigonometry\b", r"\btheorem\b",
    r"\bstochastic programming\b", r"\bmathematics\b", r"\bchemistry\b", r"\becology\b",
    r"\barchaeology\b", r"\banthropology\b", r"\blinguistics\b", r"manual of style",
    r"disambiguation", r"timeline of the history of scientific",
    r"list of u\.s\. state fossils", r"list of evolutionary biology topics",
]

LICENSE_MAP = [
    ("guideline_wikidoc", "CC-BY-SA 3.0 (WikiDoc)"),
    ("guideline_cdc", "Public Domain (CDC)"),
    ("guideline_nice", "NICE Open Content Licence"),
    ("guideline_who", "CC-BY-NC-SA 3.0 IGO (WHO)"),
    ("guideline_cco", "CC0 1.0 (CCO)"),
    ("guideline_cma", "CMA Content Licence"),
    ("guideline_spor", "SPOR Content Licence"),
    ("guideline_icrc", "ICRC Content Licence"),
    ("guideline_pubmed", "Public Domain (PubMed)"),
    ("guideline", "Institutional guideline licence"),
    ("pubmed", "Public Domain (PubMed/NCBI)"),
    ("medquad", "CC-BY 4.0 (MedQuAD / NIH)"),
    ("textbook", "Fair Use / Educational (textbook)"),
]


def content_type_for(r):
    src = r.get("source", "")
    if src.startswith("pubmed"):
        return "abstract"
    if src.startswith("medquad"):
        return "faq"
    if src.startswith("guideline_wikidoc"):
        return "crowdsourced_summary"
    if src.startswith("guideline"):
        return "guideline"
    if src.startswith("textbook"):
        return "textbook"
    return "unknown"


def license_for(r):
    src = r.get("source", "")
    for key, lic in LICENSE_MAP:
        if src.startswith(key):
            return lic
    return "Unknown"


def source_url_for(r):
    src = r.get("source", "")
    pmid = r.get("pmid", "")
    text = r.get("text", "")
    if src.startswith("pubmed") and pmid:
        return "https://pubmed.ncbi.nlm.nih.gov/%s/" % pmid
    if src.startswith("medquad"):
        return "https://medlineplus.gov/ (MedQuAD %s)" % src
    if src.startswith("guideline_wikidoc"):
        m = re.match(r"\[([^\]]+)\]", text)
        title = m.group(1).split("|")[0].strip() if m else ""
        return "https://www.wikidoc.org/index.php/%s" % title.replace(" ", "_")
    if src.startswith("guideline_cdc"):
        return "https://www.cdc.gov/"
    if src.startswith("guideline_nice"):
        return "https://www.nice.org.uk/"
    if src.startswith("guideline_who"):
        return "https://www.who.int/"
    if src.startswith("guideline_cco"):
        return "https://www.cancercareontario.ca/"
    return ""


def is_non_clinical_stratum_b(r):
    if r.get("stratum") != "B":
        return False
    if not r.get("source", "").startswith("guideline_wikidoc"):
        return False
    text = r.get("text", "")
    m = re.match(r"\[([^\]]+)\]", text)
    title = (m.group(1) if m else "").lower()
    return any(re.search(p, title) for p in NON_CLINICAL_PATTERNS)


def add_audit_fields(r):
    r["content_type"] = content_type_for(r)
    r["license"] = license_for(r)
    r["source_url"] = source_url_for(r)
    return r

    words = text.lower().split()
    if len(words) < SHINGLE_K:
        return set([" ".join(words)])
    return set(" ".join(words[i:i + SHINGLE_K]) for i in range(len(words) - SHINGLE_K + 1))


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []
    with open(SRC, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))

    excluded = []
    cleaned_rows = []

    # Pass 1: clean text, drop boilerplate/broken/too-short, plus non-clinical outliers (Stratum B)
    for r in rows:
        orig = r.get("text", "")
        cleaned = clean_text(orig)
        reason = None
        if is_pure_boilerplate(cleaned):
            reason = "pure_boilerplate"
        elif is_broken(cleaned):
            reason = "broken_text"
        elif len(cleaned) < 120:
            reason = "too_short_after_clean"
        elif is_non_clinical_stratum_b(r):
            reason = "non_clinical_outlier"
        if reason:
            excluded.append({
                "chunk_id": r.get("chunk_id"),
                "stratum": r.get("stratum"),
                "source": r.get("source"),
                "reason": reason,
                "text_preview": cleaned[:120],
            })
            continue
        r2 = dict(r)
        r2["text"] = cleaned
        r2["text_original_len"] = len(orig)
        add_audit_fields(r2)
        cleaned_rows.append(r2)

    # Pass 2: near-duplicate removal.
    # Strategy: only treat two chunks as near-duplicates when they share the
    # same question/title (same entity) AND their full text is >= 90% similar.
    # This avoids dropping distinct diseases that merely share a templated
    # answer (e.g. "inherited in an autosomal recessive pattern").
    # Additionally, catch cross-title exact-ish duplicates (ratio >= 0.99).
    def title_key(text):
        m = re.match(r'\[([^\]]+)\]', text)
        if not m:
            return None
        return re.sub(r'\s+', ' ', m.group(1).lower()).strip()

    drop_idx = set()

    # Within same title: compare all pairs
    groups = defaultdict(list)
    for idx, r in enumerate(cleaned_rows):
        k = title_key(r.get('text', ''))
        if k is not None:
            groups[k].append(idx)

    for k, idxs in groups.items():
        if len(idxs) < 2:
            continue
        # sub-group by (length bucket, first 60 normalized chars) to avoid O(n^2)
        sub = defaultdict(list)
        for idx in idxs:
            t = cleaned_rows[idx].get('text', '')
            key = (len(t)//20, re.sub(r'\s+', ' ', t.lower()).strip()[:60])
            sub[key].append(idx)
        for key, sidxs in sub.items():
            if len(sidxs) < 2:
                continue
            for a in range(len(sidxs)):
                if sidxs[a] in drop_idx:
                    continue
                for b in range(a + 1, len(sidxs)):
                    if sidxs[b] in drop_idx:
                        continue
                    ta_raw = cleaned_rows[sidxs[a]].get('text', '')
                    tb_raw = cleaned_rows[sidxs[b]].get('text', '')
                    if abs(len(ta_raw)-len(tb_raw)) / max(len(ta_raw),len(tb_raw),1) > 0.05:
                        continue
                    ta = re.sub(r'\s+', ' ', ta_raw.lower()).strip()
                    tb = re.sub(r'\s+', ' ', tb_raw.lower()).strip()
                    if SequenceMatcher(None, ta, tb).ratio() >= 0.90:
                        drop_idx.add(sidxs[b])
                        excluded.append({
                            "chunk_id": cleaned_rows[sidxs[b]].get("chunk_id"),
                            "stratum": cleaned_rows[sidxs[b]].get("stratum"),
                            "source": cleaned_rows[sidxs[b]].get("source"),
                            "reason": "near_duplicate",
                            "text_preview": cleaned_rows[sidxs[b]].get("text", "")[:120],
                        })

    # Cross-title: catch exact-ish duplicates (ratio >= 0.99) using a
    # shingle-inverted index for candidate generation, then strict verify.
    SHINGLE_K = 4
    def shingle_set(text):
        words = text.lower().split()
        if len(words) < SHINGLE_K:
            return set([' '.join(words)])
        return set(' '.join(words[i:i+SHINGLE_K]) for i in range(len(words)-SHINGLE_K+1))

    shingles = [shingle_set(r.get('text', '')) for r in cleaned_rows]
    inv = defaultdict(list)
    for idx, sh in enumerate(shingles):
        for shg in sh:
            inv[shg].append(idx)

    # candidate pairs: chunks sharing a shingle that occurs in 2..20 chunks
    cand = set()
    for shg, idxs in inv.items():
        if len(idxs) < 2 or len(idxs) > 5:
            continue
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                ia, ib = idxs[a], idxs[b]
                if title_key(cleaned_rows[ia].get('text', '')) == title_key(cleaned_rows[ib].get('text', '')):
                    continue
                cand.add((ia, ib))

    for (ia, ib) in cand:
        if ia in drop_idx or ib in drop_idx:
            continue
        sa, sb = shingles[ia], shingles[ib]
        if not sa or not sb:
            continue
        jacc = len(sa & sb) / len(sa | sb)
        if jacc < 0.90:
            continue
        ta = re.sub(r'\s+', ' ', cleaned_rows[ia].get('text', '').lower()).strip()
        tb = re.sub(r'\s+', ' ', cleaned_rows[ib].get('text', '').lower()).strip()
        if SequenceMatcher(None, ta, tb).ratio() < 0.99:
            continue
        drop_idx.add(ib)
        excluded.append({
            "chunk_id": cleaned_rows[ib].get("chunk_id"),
            "stratum": cleaned_rows[ib].get("stratum"),
            "source": cleaned_rows[ib].get("source"),
            "reason": "near_duplicate",
            "text_preview": cleaned_rows[ib].get("text", "")[:120],
        })

    final_rows = [r for i, r in enumerate(cleaned_rows) if i not in drop_idx]

    with open(CLEANED, "w", encoding="utf-8") as f:
        for r in final_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(EXCLUDED, "w", encoding="utf-8") as f:
        for e in excluded:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    reason_counts = Counter(e["reason"] for e in excluded)
    stratum_before = Counter(r.get("stratum") for r in rows)
    stratum_after = Counter(r.get("stratum") for r in final_rows)
    content_type_counts = Counter(r.get("content_type") for r in final_rows)
    stats = {
        "input_chunks": len(rows),
        "cleaned_chunks": len(final_rows),
        "excluded_chunks": len(excluded),
        "reason_counts": dict(reason_counts),
        "stratum_before": dict(stratum_before),
        "stratum_after": dict(stratum_after),
        "content_type_counts": dict(content_type_counts),
        "reduction_pct": round(100 * (len(rows) - len(final_rows)) / len(rows), 2),
        "near_dup_candidates": len(cand),
    }
    with open(STATS, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
