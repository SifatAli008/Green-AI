import json
import re
from collections import Counter

Q = "kaggle_working/scale50k_v6_out/medquad_test_holdout.jsonl"
C = "kaggle_working/scale50k_v6_out/rag_index_50k/chunks_paper_50k.jsonl"

TEMPLATES = [
    (r"^what (?:causes|is the cause of|are the causes of) (.+?)\s*\?*$", "cause"),
    (r"^what are the treatments? (?:for|of) (.+?)\s*\?*$", "treatment"),
    (r"^how (?:is|are) (.+?) treated\s*\?*$", "treatment"),
    (r"^how to (?:diagnose|treat) (.+?)\s*\?*$", "diagnosis"),
    (r"^what are the (?:symptoms?|signs?) (?:of|for) (.+?)\s*\?*$", "symptom"),
    (r"^who is at risk for (.+?)\s*\?*$", "susceptibility"),
    (r"^what are the (?:risk factors for|chances of getting) (.+?)\s*\?*$", "susceptibility"),
    (r"^what are the (?:genetic changes?|genes?) (?:related to|associated with|in) (.+?)\s*\?*$", "genetic"),
    (r"^what are the stages of (.+?)\s*\?*$", "stages"),
    (r"^what are the complications of (.+?)\s*\?*$", "complications"),
    (r"^what (?:exams|tests) (?:and tests )?(?:are used )?to diagnose (.+?)\s*\?*$", "exams"),
    (r"^how (?:can|is) (.+?) (?:be )?prevent(?:ed)?\s*\?*$", "prevention"),
    (r"^what is the outlook for (.+?)\s*\?*$", "prognosis"),
    (r"^is (.+?) inherited\s*\?*$", "inheritance"),
    (r"^how many people are affected by (.+?)\s*\?*$", "frequency"),
    (r"^what is the pathophysiology of (.+?)\s*\?*$", "pathophysiology"),
    (r"^what (?:is|are) (?:the )?(.+?)\s*\?*$", "info"),
]


def extract_entity(question: str):
    q = re.sub(r"\s+", " ", (question or "").strip().lower())
    for pat, qtype in TEMPLATES:
        m = re.match(pat, q)
        if m:
            ent = m.group(1).strip(" ?.,;:")
            ent = re.sub(r"^(a|an|the)\s+", "", ent)
            if len(ent) >= 3:
                return ent, qtype
    return None, None


def norm(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def main():
    rows = [json.loads(l) for l in open(C, encoding="utf-8") if l.strip()]
    print("chunks:", len(rows))
    by_stratum = {}
    for r in rows:
        by_stratum.setdefault(r["stratum"], []).append(norm(r.get("title", "") + " " + r.get("text", "")))

    qs = [json.loads(l) for l in open(Q, encoding="utf-8") if l.strip()]
    print("questions:", len(qs))
    unmatched = 0
    cover = Counter()
    per_q = []
    for q in qs:
        ent, qtype = extract_entity(q.get("question", ""))
        if not ent:
            unmatched += 1
            continue
        en = norm(ent)
        if len(en) < 4:
            unmatched += 1
            continue
        counts = {s: sum(1 for t in texts if en in t) for s, texts in by_stratum.items()}
        per_q.append((ent, qtype, counts))
        for s, c in counts.items():
            if c > 0:
                cover[s] += 1
    print("entity extracted:", len(per_q), "unmatched:", unmatched)
    print("queries with >=1 gold per stratum:", dict(cover))
    for ent, qt, c in per_q[:8]:
        print(" ", qt, "|", ent, "|", c)


if __name__ == "__main__":
    main()
