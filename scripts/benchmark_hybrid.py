import json
import os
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

# 1. Build Flat & Section-Aware BM25 indexes
flat_corpus = [chem_tokenize(c["text"]) for c in chunks]
sec_corpus = [chem_tokenize(c["section"] + " " + c["section"]) + chem_tokenize(c["text"]) for c in chunks]

t0 = time.perf_counter()
bm25_flat = BM25Okapi(flat_corpus)
bm25_sec = BM25Okapi(sec_corpus)
bm25_build_ms = (time.perf_counter() - t0) * 1000

# 2. Build 64-dim Dense LSA (TF-IDF + Truncated SVD) purely in NumPy
t1 = time.perf_counter()
doc_feats = [featurize(c["section"] + " " + c["text"]) for c in chunks]
df = {}
for feats in doc_feats:
    for ft in set(feats):
        df[ft] = df.get(ft, 0) + 1

kept_feats = [ft for ft, cnt in df.items() if cnt >= 2]
vocab = {ft: idx for idx, ft in enumerate(kept_feats)}
N = len(chunks)
V = len(vocab)
idf = np.zeros(V, dtype=np.float32)
for ft, idx in vocab.items():
    idf[idx] = np.log((N + 1) / (df[ft] + 1)) + 1.0

tfidf = np.zeros((N, V), dtype=np.float32)
for i, feats in enumerate(doc_feats):
    for ft in feats:
        idx = vocab.get(ft)
        if idx is not None:
            tfidf[i, idx] += 1.0
tfidf = np.log1p(tfidf) * idf

U, S, Vt = np.linalg.svd(tfidf, full_matrices=False)
k = min(64, len(S))
proj = Vt[:k].T * S[:k]
doc_dense = U[:, :k] * S[:k]
doc_dense /= np.linalg.norm(doc_dense, axis=1, keepdims=True) + 1e-9
dense_build_ms = (time.perf_counter() - t1) * 1000

def dense_scores(query):
    q_vec = np.zeros(V, dtype=np.float32)
    for ft in featurize(query):
        idx = vocab.get(ft)
        if idx is not None:
            q_vec[idx] += 1.0
    q_vec = np.log1p(q_vec) * idf
    q_emb = q_vec @ proj
    q_emb /= np.linalg.norm(q_emb) + 1e-9
    return doc_dense @ q_emb

def score_flat(q):
    return np.array(bm25_flat.get_scores(chem_tokenize(q)), dtype=np.float32)

def score_sec(q):
    return np.array(bm25_sec.get_scores(chem_tokenize(q)), dtype=np.float32)

def score_hybrid(q, alpha=0.65):
    s_lex = score_sec(q)
    s_den = dense_scores(q)
    if s_lex.max() > s_lex.min():
        s_lex = (s_lex - s_lex.min()) / (s_lex.max() - s_lex.min())
    if s_den.max() > s_den.min():
        s_den = (s_den - s_den.min()) / (s_den.max() - s_den.min())
    return alpha * s_lex + (1.0 - alpha) * s_den

def evaluate(name, score_fn, pad_before=0, pad_after=0):
    r1 = r3 = r5 = 0
    mrr_sum = 0.0
    latencies = []
    for q in eval_qs:
        ex_p = q["exercise_pdf_page"]
        gold = set(range(max(11, ex_p - 2 - pad_before), ex_p + pad_after + 1))
        qt0 = time.perf_counter()
        scores = score_fn(q["question"])
        ranked = np.argsort(-scores)[:5]
        latencies.append((time.perf_counter() - qt0) * 1000)

        pages = [chunks[i]["pdf_page"] for i in ranked]
        if pages[0] in gold:
            r1 += 1
        if any(p in gold for p in pages[:3]):
            r3 += 1
        if any(p in gold for p in pages[:5]):
            r5 += 1
        for rank, p in enumerate(pages, start=1):
            if p in gold:
                mrr_sum += 1.0 / rank
                break

    n = len(eval_qs)
    return {
        "system": name,
        "window": f"[p-{2+pad_before}, p+{pad_after}]",
        "recall_at_1": round(r1 / n * 100, 1),
        "recall_at_3": round(r3 / n * 100, 1),
        "recall_at_5": round(r5 / n * 100, 1),
        "mrr": round(mrr_sum / n, 3),
        "avg_query_ms": round(float(np.mean(latencies)), 2),
        "ram_mb": round(proc.memory_info().rss / (1024 * 1024), 1)
    }

systems = [
    ("C: Flat Chem-BM25", score_flat),
    ("D: Section Chem-BM25", score_sec),
    ("E: Hybrid (Sec-BM25 + LSA)", score_hybrid),
]

all_results = []
for pad_b, pad_a, label in [(0, 0, "STRICT WINDOW [p-2, p]"), (1, 1, "WORKED-EXAMPLE WINDOW [p-3, p+1]")]:
    print(f"\n=== {label} (n={len(eval_qs)} questions) ===")
    print(f"{'System':<28} {'R@1':>6} {'R@3':>6} {'R@5':>6} {'MRR':>7} {'ms/q':>7} {'RAM(MB)':>8}")
    print("-" * 72)
    for name, fn in systems:
        res = evaluate(name, fn, pad_b, pad_a)
        all_results.append(res)
        print(f"{res['system']:<28} {res['recall_at_1']:>5.1f}% {res['recall_at_3']:>5.1f}% {res['recall_at_5']:>5.1f}% {res['mrr']:>7.3f} {res['avg_query_ms']:>7.2f} {res['ram_mb']:>8.1f}")

with open("results/hybrid_ablation.json", "w", encoding="utf-8") as f:
    json.dump({
        "bm25_build_ms": round(bm25_build_ms, 1),
        "dense_lsa_build_ms": round(dense_build_ms, 1),
        "vocab_size": V,
        "results": all_results
    }, f, indent=2)
