import json
import os
import pickle
import re
import time
import numpy as np
import psutil
from rank_bm25 import BM25Okapi

proc = psutil.Process(os.getpid())

with open("data/processed/chem_chunks.jsonl", encoding="utf-8") as f:
    chunks = [json.loads(line) for line in f]

with open("data/processed/chem_eval_questions.jsonl", encoding="utf-8") as f:
    eval_qs = [q for q in (json.loads(line) for line in f) if q["target_pdf_pages"]]

STOPWORDS = {
    "the", "of", "and", "to", "in", "a", "is", "are", "for", "that", "as",
    "with", "on", "by", "be", "an", "or", "at", "from", "this", "which",
    "what", "how", "calculate", "following", "each", "write", "explain", "solution"
}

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

sec_corpus = [chem_tokenize(c["section"] + " " + c["section"]) + chem_tokenize(c["text"]) for c in chunks]
bm25_d = BM25Okapi(sec_corpus)

doc_feats = [featurize(c["section"] + " " + c["text"]) for c in chunks]
df = {}
for feats in doc_feats:
    for ft in set(feats):
        df[ft] = df.get(ft, 0) + 1

kept_feats = [ft for ft, cnt in df.items() if cnt >= 2]
vocab = {ft: idx for idx, ft in enumerate(kept_feats)}
N, V = len(chunks), len(vocab)
idf = np.array([np.log((N + 1) / (df[ft] + 1)) + 1.0 for ft in kept_feats], dtype=np.float32)

tfidf = np.zeros((N, V), dtype=np.float32)
for i, feats in enumerate(doc_feats):
    for ft in feats:
        idx = vocab.get(ft)
        if idx is not None:
            tfidf[i, idx] += 1.0
tfidf = np.log1p(tfidf) * idf

U, S, Vt = np.linalg.svd(tfidf, full_matrices=False)
k = min(64, len(S))
proj = (Vt[:k].T * S[:k]).astype(np.float32)
doc_dense = (U[:, :k] * S[:k]).astype(np.float32)
doc_dense /= np.linalg.norm(doc_dense, axis=1, keepdims=True) + 1e-9

formula_pat = re.compile(r"([A-Z][a-z]?\d|\b(ph|poh|ka|kb|kw|emf)\b|\d+\.\d+)")

def norm01(arr):
    mn, mx = float(arr.min()), float(arr.max())
    return (arr - mn) / (mx - mn) if mx > mn else np.zeros_like(arr)

def score_hybrid_fixed(q, alpha=0.65):
    s_lex = norm01(np.array(bm25_d.get_scores(chem_tokenize(q)), dtype=np.float32))
    q_vec = np.zeros(V, dtype=np.float32)
    for ft in featurize(q):
        idx = vocab.get(ft)
        if idx is not None:
            q_vec[idx] += 1.0
    q_emb = (np.log1p(q_vec) * idf) @ proj
    q_emb /= np.linalg.norm(q_emb) + 1e-9
    s_den = norm01(doc_dense @ q_emb)
    return alpha * s_lex + (1.0 - alpha) * s_den

def score_adaptive(q):
    alpha = 0.80 if formula_pat.search(q) else 0.45
    return score_hybrid_fixed(q, alpha=alpha)

def eval_retriever(name, fn, pad_b=1, pad_a=1):
    r1 = r3 = r5 = 0
    mrr = 0.0
    for q in eval_qs:
        ex_p = q["exercise_pdf_page"]
        gold = set(range(max(11, ex_p - 2 - pad_b), ex_p + pad_a + 1))
        ranked = np.argsort(-fn(q["question"]))[:5]
        pages = [chunks[i]["pdf_page"] for i in ranked]
        if pages[0] in gold:
            r1 += 1
        if any(p in gold for p in pages[:3]):
            r3 += 1
        if any(p in gold for p in pages[:5]):
            r5 += 1
        for rank, p in enumerate(pages, start=1):
            if p in gold:
                mrr += 1.0 / rank
                break
    n = len(eval_qs)
    return {
        "system": name,
        "window": f"[p-{2+pad_b}, p+{pad_a}]",
        "r1": round(r1 / n * 100, 1),
        "r3": round(r3 / n * 100, 1),
        "r5": round(r5 / n * 100, 1),
        "mrr": round(mrr / n, 3),
    }

# 1,000-query latency stress benchmark
lat_ms = []
for idx in range(1000):
    q_txt = eval_qs[idx % len(eval_qs)]["question"]
    t0 = time.perf_counter()
    _ = score_adaptive(q_txt)
    lat_ms.append((time.perf_counter() - t0) * 1000)

index_bytes = len(pickle.dumps({"bm25": bm25_d, "vocab": vocab, "idf": idf, "proj": proj, "doc_dense": doc_dense}))
sys_profile = {
    "n_benchmark_queries": 1000,
    "p50_latency_ms": round(float(np.percentile(lat_ms, 50)), 2),
    "p95_latency_ms": round(float(np.percentile(lat_ms, 95)), 2),
    "mean_latency_ms": round(float(np.mean(lat_ms)), 2),
    "serialized_index_kb": round(index_bytes / 1024, 1),
    "process_ram_mb": round(proc.memory_info().rss / (1024 * 1024), 1),
}

rows = [
    eval_retriever("E: Fixed Hybrid (a=0.65)", score_hybrid_fixed, 0, 0),
    eval_retriever("F: Adaptive Router (a=0.80/0.45)", score_adaptive, 0, 0),
    eval_retriever("E: Fixed Hybrid (a=0.65)", score_hybrid_fixed, 1, 1),
    eval_retriever("F: Adaptive Router (a=0.80/0.45)", score_adaptive, 1, 1),
]

with open("results/adaptive_router_and_systems.json", "w", encoding="utf-8") as f:
    json.dump({"retrieval": rows, "systems_profile": sys_profile}, f, indent=2)

print("\n=== ADAPTIVE QUERY-ROUTED HYBRID COMPARISON ===")
print(f"{'System':<32} {'Window':<11} {'R@1':>6} {'R@3':>6} {'R@5':>6} {'MRR':>7}")
print("-" * 74)
for r in rows:
    print(f"{r['system']:<32} {r['window']:<11} {r['r1']:>5.1f}% {r['r3']:>5.1f}% {r['r5']:>5.1f}% {r['mrr']:>7.3f}")

print("\n=== 1,000-QUERY EDGE SYSTEMS PROFILE ===")
for k_name, val in sys_profile.items():
    print(f"  {k_name}: {val}")
