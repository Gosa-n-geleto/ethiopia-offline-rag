import json
import pickle
import re
import time
import numpy as np
import pymupdf
from rank_bm25 import BM25Okapi

with open("data/processed/chem_full_chunks.jsonl", encoding="utf-8") as f:
    clean_chunks = [json.loads(line) for line in f]

with open("data/processed/chem_full_eval_questions.jsonl", encoding="utf-8") as f:
    eval_qs = [q for q in (json.loads(line) for line in f) if not q["is_review"]]

# Reconstruct leak-free raw PyMuPDF baseline chunks across all 5 units
doc = pymupdf.open("data/raw/grade12_chemistry.pdf")
ex_stop = re.compile(r"^\s*(Review\s+Exercises?|Exercise\s+\d+\.\d+)", re.I)
lesson_pages_set = sorted({c["pdf_page"] for c in clean_chunks})
raw_chunks = []
for p_num in lesson_pages_set:
    raw_txt = doc[p_num - 1].get_text("text")
    kept = []
    for line in raw_txt.splitlines():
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

bm25_a = BM25Okapi([std_tokenize(c["text"]) for c in raw_chunks])
bm25_b = BM25Okapi([std_tokenize(c["text"]) for c in clean_chunks])
bm25_c = BM25Okapi([chem_tokenize(c["text"]) for c in clean_chunks])
bm25_d = BM25Okapi([chem_tokenize(c["section"] + " " + c["section"]) + chem_tokenize(c["text"]) for c in clean_chunks])

doc_feats = [featurize(c["section"] + " " + c["text"]) for c in clean_chunks]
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

U, S, Vt = np.linalg.svd(tfidf, full_matrices=False)

def build_lsa(rank_k):
    k = min(rank_k, len(S))
    proj = (Vt[:k].T * S[:k]).astype(np.float32)
    doc_emb = (U[:, :k] * S[:k]).astype(np.float32)
    doc_emb /= np.linalg.norm(doc_emb, axis=1, keepdims=True) + 1e-9
    return proj, doc_emb

proj64, doc_dense64 = build_lsa(64)

def norm01(arr):
    mn, mx = float(arr.min()), float(arr.max())
    return (arr - mn) / (mx - mn) if mx > mn else np.zeros_like(arr)

def dense_scores_with(q, proj, doc_emb):
    q_vec = np.zeros(V, dtype=np.float32)
    for ft in featurize(q):
        idx = vocab.get(ft)
        if idx is not None:
            q_vec[idx] += 1.0
    q_emb = (np.log1p(q_vec) * idf) @ proj
    q_emb /= np.linalg.norm(q_emb) + 1e-9
    return doc_emb @ q_emb

formula_pat = re.compile(r"([A-Z][a-z]?\d|\b(ph|poh|ka|kb|kw|emf)\b|\d+\.\d+)")

def score_hybrid(q, alpha, proj=proj64, doc_emb=doc_dense64):
    s_lex = norm01(np.array(bm25_d.get_scores(chem_tokenize(q)), dtype=np.float32))
    s_den = norm01(dense_scores_with(q, proj, doc_emb))
    return alpha * s_lex + (1.0 - alpha) * s_den

def score_adaptive(q):
    alpha = 0.80 if formula_pat.search(q) else 0.45
    return score_hybrid(q, alpha)

def per_question_metrics(chunks_ref, score_fn, pad_b=1, pad_a=1):
    r1_list, r3_list, r5_list, rr_list = [], [], [], []
    for q in eval_qs:
        ex_p = q["exercise_pdf_page"]
        gold = set(range(max(11, ex_p - 2 - pad_b), ex_p + pad_a + 1))
        ranked = np.argsort(-score_fn(q["question"]))[:5]
        pages = [chunks_ref[i]["pdf_page"] for i in ranked]
        r1_list.append(1.0 if pages[0] in gold else 0.0)
        r3_list.append(1.0 if any(p in gold for p in pages[:3]) else 0.0)
        r5_list.append(1.0 if any(p in gold for p in pages[:5]) else 0.0)
        rr = 0.0
        for rank, p in enumerate(pages, start=1):
            if p in gold:
                rr = 1.0 / rank
                break
        rr_list.append(rr)
    return {
        "r1": np.array(r1_list),
        "r3": np.array(r3_list),
        "r5": np.array(r5_list),
        "mrr": np.array(rr_list),
    }

systems = [
    ("A: Raw PDF + Std BM25", raw_chunks, lambda q: np.array(bm25_a.get_scores(std_tokenize(q)))),
    ("B: Two-Pass + Std BM25", clean_chunks, lambda q: np.array(bm25_b.get_scores(std_tokenize(q)))),
    ("C: Flat Chem-BM25", clean_chunks, lambda q: np.array(bm25_c.get_scores(chem_tokenize(q)))),
    ("D: Section Chem-BM25", clean_chunks, lambda q: np.array(bm25_d.get_scores(chem_tokenize(q)))),
    ("E: Dense-Only LSA (k=64)", clean_chunks, lambda q: dense_scores_with(q, proj64, doc_dense64)),
    ("F: Fixed Hybrid (a=0.65)", clean_chunks, lambda q: score_hybrid(q, 0.65)),
    ("G: Adaptive Router (0.80/0.45)", clean_chunks, score_adaptive),
]

pq_worked = {}
main_rows = []
print(f"\n=== FULL-BOOK RETRIEVAL BENCHMARK (Units 1-5, n={len(eval_qs)} questions, 558 chunks) ===")
print(f"{'System Variant':<32} {'R@1':>6} {'R@3':>6} {'R@5':>6} {'MRR':>7}")
print("-" * 62)
for name, ch, fn in systems:
    m = per_question_metrics(ch, fn, 1, 1)
    pq_worked[name] = m
    row = {
        "system": name,
        "r1": round(float(m["r1"].mean() * 100), 1),
        "r3": round(float(m["r3"].mean() * 100), 1),
        "r5": round(float(m["r5"].mean() * 100), 1),
        "mrr": round(float(m["mrr"].mean()), 3),
    }
    main_rows.append(row)
    print(f"{name:<32} {row['r1']:>5.1f}% {row['r3']:>5.1f}% {row['r5']:>5.1f}% {row['mrr']:>7.3f}")

# 10,000-resample Paired Bootstrap Significance Test (System G vs Baselines)
rng = np.random.default_rng(42)
n_q = len(eval_qs)
boot_idx = rng.integers(0, n_q, size=(10000, n_q))

g_mrr = pq_worked["G: Adaptive Router (0.80/0.45)"]["mrr"]
g_r1 = pq_worked["G: Adaptive Router (0.80/0.45)"]["r1"]

bootstrap_tests = []
print("\n=== PAIRED BOOTSTRAP SIGNIFICANCE (B=10,000, Adaptive Router vs Baselines) ===")
for base_name in ["A: Raw PDF + Std BM25", "D: Section Chem-BM25", "E: Dense-Only LSA (k=64)"]:
    b_mrr = pq_worked[base_name]["mrr"]
    b_r1 = pq_worked[base_name]["r1"]
    diff_mrr = g_mrr[boot_idx].mean(axis=1) - b_mrr[boot_idx].mean(axis=1)
    diff_r1 = (g_r1[boot_idx].mean(axis=1) - b_r1[boot_idx].mean(axis=1)) * 100.0
    ci_mrr = np.percentile(diff_mrr, [2.5, 97.5])
    p_mrr = float(np.mean(diff_mrr <= 0))
    p_r1 = float(np.mean(diff_r1 <= 0))
    rec = {
        "baseline": base_name,
        "delta_r1_pct": round(float((g_r1.mean() - b_r1.mean()) * 100), 1),
        "p_value_r1": round(p_r1, 4),
        "delta_mrr": round(float(g_mrr.mean() - b_mrr.mean()), 3),
        "mrr_95_ci": [round(float(ci_mrr[0]), 3), round(float(ci_mrr[1]), 3)],
        "p_value_mrr": round(p_mrr, 4),
    }
    bootstrap_tests.append(rec)
    print(f"vs {base_name:<25} | dR@1={rec['delta_r1_pct']:+5.1f}% (p={rec['p_value_r1']:.4f}) | dMRR={rec['delta_mrr']:+.3f} 95%CI[{rec['mrr_95_ci'][0]:+.3f},{rec['mrr_95_ci'][1]:+.3f}] (p={rec['p_value_mrr']:.4f})")

# Hyperparameter sensitivity sweep: fusion alpha & SVD rank k
alpha_sweep = []
for a in [0.0, 0.2, 0.4, 0.5, 0.65, 0.8, 1.0]:
    m = per_question_metrics(clean_chunks, lambda q, al=a: score_hybrid(q, al), 1, 1)
    alpha_sweep.append({
        "alpha": a,
        "r1": round(float(m["r1"].mean() * 100), 1),
        "r3": round(float(m["r3"].mean() * 100), 1),
        "mrr": round(float(m["mrr"].mean()), 3),
    })

rank_sweep = []
for rk in [16, 32, 64, 128]:
    pk, dk = build_lsa(rk)
    m = per_question_metrics(clean_chunks, lambda q, p=pk, d=dk: score_hybrid(q, 0.80 if formula_pat.search(q) else 0.45, p, d), 1, 1)
    sz_kb = round(len(pickle.dumps({"bm25": bm25_d, "vocab": vocab, "idf": idf, "proj": pk, "doc": dk})) / 1024, 1)
    rank_sweep.append({
        "svd_rank_k": rk,
        "r1": round(float(m["r1"].mean() * 100), 1),
        "r3": round(float(m["r3"].mean() * 100), 1),
        "mrr": round(float(m["mrr"].mean()), 3),
        "index_kb": sz_kb,
    })

print("\n=== SVD RANK SENSITIVITY (Adaptive Router across Units 1-5) ===")
for r in rank_sweep:
    print(f"  k={r['svd_rank_k']:<3} | R@1={r['r1']:>5.1f}% | R@3={r['r3']:>5.1f}% | MRR={r['mrr']:.3f} | Index={r['index_kb']} KB")

with open("results/full_book_benchmark.json", "w", encoding="utf-8") as f:
    json.dump({
        "n_questions": len(eval_qs),
        "n_chunks": len(clean_chunks),
        "vocab_size": V,
        "systems": main_rows,
        "bootstrap_significance": bootstrap_tests,
        "alpha_sweep": alpha_sweep,
        "rank_sweep": rank_sweep,
    }, f, indent=2)
