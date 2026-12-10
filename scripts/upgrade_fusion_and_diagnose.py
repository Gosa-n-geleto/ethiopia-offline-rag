import json
import re
import numpy as np
import pymupdf
from rank_bm25 import BM25Okapi

with open("data/processed/chem_full_chunks.jsonl", encoding="utf-8") as f:
    clean_chunks = [json.loads(line) for line in f]

with open("data/processed/chem_full_eval_questions.jsonl", encoding="utf-8") as f:
    eval_qs = [q for q in (json.loads(line) for line in f) if not q["is_review"]]

doc = pymupdf.open("data/raw/grade12_chemistry.pdf")
ex_stop = re.compile(r"^\s*(Review\s+Exercises?|Exercise\s+\d+\.\d+)", re.I)
raw_chunks = []
for p_num in sorted({c["pdf_page"] for c in clean_chunks}):
    kept = []
    for line in doc[p_num - 1].get_text("text").splitlines():
        if ex_stop.match(line):
            break
        if line.strip():
            kept.append(line.strip())
    buf, buf_len = [], 0
    for line in kept:
        buf.append(line)
        buf_len += len(line) + 1
        if buf_len >= 800:
            raw_chunks.append({"pdf_page": p_num, "text": "\n".join(buf)})
            buf, buf_len = buf[-2:], sum(len(x) + 1 for x in buf[-2:])
    if buf:
        raw_chunks.append({"pdf_page": p_num, "text": "\n".join(buf)})

STOPWORDS = {
    "the", "of", "and", "to", "in", "a", "is", "are", "for", "that", "as",
    "with", "on", "by", "be", "an", "or", "at", "from", "this", "which",
    "what", "how", "calculate", "following", "each", "write", "explain", "solution"
}

def std_tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())

def chem_tokenize(text):
    t = text.lower()
    t = re.sub(r"\b([a-z0-9]+)\s*([+-])\b", r"\1\2", t)
    raw_tokens = re.findall(r"[a-z0-9]+[+-]?|[+-]", t)
    tokens = []
    for tok in raw_tokens:
        if tok in STOPWORDS or not tok:
            continue
        tokens.append(tok)
        if tok.endswith(("+", "-")) and len(tok) > 2:
            tokens.append(tok[:-1])
    return tokens

def featurize(text):
    toks = chem_tokenize(text)
    feats = list(toks)
    for tok in toks:
        if tok.isalpha() and len(tok) >= 5:
            feats.extend(f"c:{tok[i:i+4]}" for i in range(len(tok) - 3))
    return feats

bm25_raw = BM25Okapi([std_tokenize(c["text"]) for c in raw_chunks])
bm25_sec = BM25Okapi([chem_tokenize(c["section"] + " " + c["section"]) + chem_tokenize(c["text"]) for c in clean_chunks])

doc_feats = [featurize(c["section"] + " " + c["section"] + " " + c["text"]) for c in clean_chunks]
df = {}
for feats in doc_feats:
    for ft in set(feats):
        df[ft] = df.get(ft, 0) + 1
kept_feats = [ft for ft, cnt in df.items() if cnt >= 2]
vocab = {ft: idx for idx, ft in enumerate(kept_feats)}
N, V = len(clean_chunks), len(vocab)
idf = np.array([np.log((N + 1) / (df[ft] + 1)) + 1.0 for ft in kept_feats], dtype=np.float32)

tfidf = np.zeros((N, V), dtype=np.float32)
for i, feats in enumerate(doc_feats):
    for ft in feats:
        idx = vocab.get(ft)
        if idx is not None:
            tfidf[i, idx] += 1.0
tfidf = np.log1p(tfidf) * idf
tfidf_norm = tfidf / (np.linalg.norm(tfidf, axis=1, keepdims=True) + 1e-9)

U, S, Vt = np.linalg.svd(tfidf, full_matrices=False)
k = 16
proj16 = (Vt[:k].T * S[:k]).astype(np.float32)
doc_lsa16 = (U[:, :k] * S[:k]).astype(np.float32)
doc_lsa16 /= np.linalg.norm(doc_lsa16, axis=1, keepdims=True) + 1e-9

def q_vecs(q):
    qv = np.zeros(V, dtype=np.float32)
    for ft in featurize(q):
        idx = vocab.get(ft)
        if idx is not None:
            qv[idx] += 1.0
    qv_w = np.log1p(qv) * idf
    qv_norm = qv_w / (np.linalg.norm(qv_w) + 1e-9)
    q_lsa = qv_w @ proj16
    q_lsa /= np.linalg.norm(q_lsa) + 1e-9
    return tfidf_norm @ qv_norm, doc_lsa16 @ q_lsa

def rrf_scores(q, r0=20.0):
    s_bm = np.array(bm25_sec.get_scores(chem_tokenize(q)), dtype=np.float32)
    s_tf, s_lsa = q_vecs(q)
    fused = np.zeros(N, dtype=np.float32)
    for scores, weight in [(s_bm, 1.2), (s_tf, 1.0), (s_lsa, 0.8)]:
        order = np.argsort(-scores)
        ranks = np.empty(N, dtype=np.float32)
        ranks[order] = np.arange(1, N + 1, dtype=np.float32)
        fused += weight / (r0 + ranks)
    return fused

def eval_pq(chunks_ref, fn):
    r1, r3, r5, rr, units = [], [], [], [], []
    for q in eval_qs:
        ex_p = q["exercise_pdf_page"]
        gold = set(range(max(11, ex_p - 3), ex_p + 2))
        ranked = np.argsort(-fn(q["question"]))[:5]
        pages = [chunks_ref[i]["pdf_page"] for i in ranked]
        r1.append(1.0 if pages[0] in gold else 0.0)
        r3.append(1.0 if any(p in gold for p in pages[:3]) else 0.0)
        r5.append(1.0 if any(p in gold for p in pages[:5]) else 0.0)
        val = 0.0
        for rk, p in enumerate(pages, 1):
            if p in gold:
                val = 1.0 / rk
                break
        rr.append(val)
        units.append(q["unit"])
    return {
        "r1": np.array(r1), "r3": np.array(r3), "r5": np.array(r5),
        "mrr": np.array(rr), "unit": np.array(units)
    }

m_raw = eval_pq(raw_chunks, lambda q: np.array(bm25_raw.get_scores(std_tokenize(q))))
m_sec = eval_pq(clean_chunks, lambda q: np.array(bm25_sec.get_scores(chem_tokenize(q))))
m_rrf = eval_pq(clean_chunks, rrf_scores)

print(f"\n=== FULL-BOOK COMPARISON WITH TRI-MODAL RRF (n={len(eval_qs)}) ===")
for label, m in [("A: Raw PDF + Std BM25", m_raw), ("D: Section Chem-BM25", m_sec), ("H: Tri-Modal RRF (BM25+TFIDF+LSA16)", m_rrf)]:
    print(f"{label:<36} | R@1={m['r1'].mean()*100:5.1f}% | R@3={m['r3'].mean()*100:5.1f}% | R@5={m['r5'].mean()*100:5.1f}% | MRR={m['mrr'].mean():.3f}")

print("\n=== PER-UNIT BREAKDOWN (Tri-Modal RRF vs Raw PDF Baseline) ===")
for u in range(1, 6):
    mask = m_rrf["unit"] == u
    print(f"  Unit {u} (n={mask.sum():>2}): Raw MRR={m_raw['mrr'][mask].mean():.3f} (R@3={m_raw['r3'][mask].mean()*100:4.1f}%) -> RRF MRR={m_rrf['mrr'][mask].mean():.3f} (R@3={m_rrf['r3'][mask].mean()*100:4.1f}%)")

rng = np.random.default_rng(42)
idx = rng.integers(0, len(eval_qs), size=(10000, len(eval_qs)))
d_mrr = m_rrf["mrr"][idx].mean(axis=1) - m_raw["mrr"][idx].mean(axis=1)
d_r1 = (m_rrf["r1"][idx].mean(axis=1) - m_raw["r1"][idx].mean(axis=1)) * 100.0
d_r3 = (m_rrf["r3"][idx].mean(axis=1) - m_raw["r3"][idx].mean(axis=1)) * 100.0
ci_mrr = np.percentile(d_mrr, [2.5, 97.5])

print("\n=== PAIRED BOOTSTRAP SIGNIFICANCE (Tri-Modal RRF vs Raw PDF Baseline, B=10,000) ===")
print(f"  dR@1 = {d_r1.mean():+5.1f}% (p = {np.mean(d_r1 <= 0):.4f})")
print(f"  dR@3 = {d_r3.mean():+5.1f}% (p = {np.mean(d_r3 <= 0):.4f})")
print(f"  dMRR = {d_mrr.mean():+.3f} 95% CI [{ci_mrr[0]:+.3f}, {ci_mrr[1]:+.3f}] (p = {np.mean(d_mrr <= 0):.4f})")

with open("results/rrf_and_unit_breakdown.json", "w", encoding="utf-8") as f:
    json.dump({
        "rrf_r1": round(float(m_rrf["r1"].mean() * 100), 1),
        "rrf_r3": round(float(m_rrf["r3"].mean() * 100), 1),
        "rrf_r5": round(float(m_rrf["r5"].mean() * 100), 1),
        "rrf_mrr": round(float(m_rrf["mrr"].mean()), 3),
        "delta_mrr_vs_raw": round(float(d_mrr.mean()), 3),
        "mrr_95_ci": [round(float(ci_mrr[0]), 3), round(float(ci_mrr[1]), 3)],
        "p_value_mrr": round(float(np.mean(d_mrr <= 0)), 4),
        "p_value_r1": round(float(np.mean(d_r1 <= 0)), 4),
        "p_value_r3": round(float(np.mean(d_r3 <= 0)), 4),
    }, f, indent=2)
