import os, sys, random, json, time
import numpy as np
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
import torch
import faiss
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModel
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import kaggle_bge_vs_medcpt as base

N = int(os.environ.get("N_SELF", "80"))
BASE = str(__import__("pathlib").Path(__file__).resolve().parent.parent)
ROOT = os.path.join(BASE, "kaggle_working/scale50k_v6_out")
CHUNKS = f"{ROOT}/rag_index_50k/chunks_paper_50k.jsonl"
BGE_IDX = f"{ROOT}/rag_index_50k/index_paper_50k.faiss"
MC_IDX = f"{ROOT}/rag_index_50k_medcpt/index_paper_50k_medcpt.faiss"

chunks = [json.loads(l) for l in open(CHUNKS, encoding="utf-8") if l.strip()]
bge_idx = faiss.read_index(BGE_IDX)
mc_idx = faiss.read_index(MC_IDX)
rng = random.Random(42)
rows = rng.sample(range(len(chunks)), N)
texts = [chunks[r]["text"] for r in rows]
out = {"n": N}
t0 = time.time()

print("loading bge...", flush=True)
bge_model = SentenceTransformer(base.BGE_MODEL, device="cpu")
bge_emb = base.l2norm(bge_model.encode(texts, convert_to_numpy=True,
                                       normalize_embeddings=True, batch_size=16))
ranks = []
for i, row in enumerate(rows):
    _, I = bge_idx.search(bge_emb[i:i + 1], 10)
    hits = np.where(I[0] == row)[0]
    ranks.append(int(hits[0] + 1) if len(hits) else 0)
out["bge_top1"] = sum(1 for r in ranks if r == 1)
out["bge_top10"] = sum(1 for r in ranks if r > 0)
print(f"BGE self-retrieval: top1 {out['bge_top1']}/{N}, in top10 {out['bge_top10']}/{N}", flush=True)

print("loading medcpt article...", flush=True)
mc_tok = AutoTokenizer.from_pretrained(base.MEDCPT_ARTICLE_MODEL)
mc_mod = AutoModel.from_pretrained(base.MEDCPT_ARTICLE_MODEL).eval()
with torch.no_grad():
    enc = mc_tok(texts, truncation=True, padding=True, max_length=512, return_tensors="pt")
    mc_emb = mc_mod(**enc).last_hidden_state[:, 0, :].float().numpy()
mc_emb = base.l2norm(mc_emb)
ranks = []
for i, row in enumerate(rows):
    _, I = mc_idx.search(mc_emb[i:i + 1], 10)
    hits = np.where(I[0] == row)[0]
    ranks.append(int(hits[0] + 1) if len(hits) else 0)
out["medcpt_top1"] = sum(1 for r in ranks if r == 1)
out["medcpt_top10"] = sum(1 for r in ranks if r > 0)
print(f"MedCPT self-retrieval: top1 {out['medcpt_top1']}/{N}, in top10 {out['medcpt_top10']}/{N}", flush=True)

out["wall_sec"] = round(time.time() - t0, 1)
json.dump(out, open(os.path.join(BASE, "kaggle_bge_vs_medcpt", "self_retrieval_check.json"), "w"), indent=2)
print("done", out, flush=True)
