import json
import re
import numpy as np
import pymupdf
from rank_bm25 import BM25Okapi

with open("data/processed/chem_full_chunks.jsonl", encoding="utf-8") as f:
    clean_chunks = [json.loads(line) for line in f]

with open("data/processed/chem_full_eval_questions.jsonl", encoding="utf-8") as f:
    eval_qs = [q for q in (json.loads(line) for line in f) if not q["is_review"]]

unit_starts = {1: 11, 2: 64, 3: 143, 4: 221, 5: 248}

# Compute exact inter-exercise lesson spans (capped at 6 pages lookback) per unit
by_unit_pages = {u: sorted({q["exercise_pdf_page"] for q in eval_qs if q["unit"] == u}) for u in range(1, 6)}
lesson_span_map = {}
for u, ex_pages in by_unit_pages.items():
    prev_p = unit_starts[u]
    for ep in ex_pages:
        start_p = max(unit_starts[u], prev_p, ep - 6)
        lesson_span_map[(u, ep)] = set(range(start_p, ep + 1))
        prev_p = ep

# Reconstruct leak-free raw PyMuPDF baseline chunks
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

# Build Unit-Level Prototypes (Units 1-5) for Hierarchical Curriculum Routing
unit_centroids = np.zeros((5, V), dtype=np.float32)
chunk_units = np.array([c["unit"] for c in clean_chunks])
for u in range(1, 6):
    u_vecs = tfidf_norm[chunk_units == u]
    cent = u_vecs.mean(axis=0)
    unit_centroids[u - 1] = cent / (np.linalg.norm(cent) + 1e-9)

def unit_probs(qv_norm, temp=0.08):
    sims = unit_centroids @ qv_norm
    exps = np.exp((sims - sims.max()) / temp)
    return exps / exps.sum()

def base_rrf(q, r0=20.0):
    s_bm = np.array(bm25_sec.get_scores(chem_tokenize(q)), dtype=np.float32)
    qv = np.zeros(V, dtype=np.float32)
    for ft in featurize(q):
        idx = vocab.get(ft)
        if idx is not None:
            qv[idx] += 1.0
    qv_w = np.log1p(qv) * idf
    qv_norm = qv_w / (np.linalg.norm(qv_w) + 1e-9)
    q_lsa = qv_w @ proj16
    q_lsa /= np.linalg.norm(q_lsa) + 1e-9

    s_tf = tfidf_norm @ qv_norm
    s_lsa = doc_lsa16 @ q_lsa

    fused = np.zeros(N, dtype=np.float32)
    for scores, w in [(s_bm, 1.2), (s_tf, 1.0), (s_lsa, 0.8)]:
        order = np.argsort(-scores)
        ranks = np.empty(N, dtype=np.float32)
        ranks[order] = np.arange(1, N + 1, dtype=np.float32)
        fused += w / (r0 + ranks)
    return fused, qv_norm

def score_auto_unit_rrf(q, lam=1.5):
    fused, qv_norm = base_rrf(q)
    probs = unit_probs(qv_norm)
    priors = np.array([1.0 + lam * probs[u - 1] for u in chunk_units], dtype=np.float32)
    return fused * priors

def score_scoped_unit_rrf(q_obj):
    fused, _ = base_rrf(q_obj["question"])
    mask = (chunk_units == q_obj["unit"]).astype(np.float32)
    return fused * mask

# Measure unit-routing accuracy across all 80 questions
unit_top1 = sum(
    1 for q in eval_qs
    if (np.argmax(unit_probs(base_rrf(q["question"])[1])) + 1) == q["unit"]
)
print(f"Automatic Unit Router Top-1 Accuracy (5 units): {unit_top1}/{len(eval_qs)} ({unit_top1/len(eval_qs)*100:.1f}%)")

def evaluate_all(chunks_ref, fn, use_q_obj=False, gold_mode="span"):
    r1, r3, r5, rr = [], [], [], []
    for q in eval_qs:
        ex_p = q["exercise_pdf_page"]
        if gold_mode == "span":
            gold = lesson_span_map[(q["unit"], ex_p)]
        else:
            gold = set(range(max(11, ex_p - 3), ex_p + 2))
        scores = fn(q) if use_q_obj else fn(q["question"])
        ranked = np.argsort(-scores)[:5]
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
    return {
        "r1": np.array(r1), "r3": np.array(r3), "r5": np.array(r5), "mrr": np.array(rr)
    }

rng = np.random.default_rng(42)
boot_idx = rng.integers(0, len(eval_qs), size=(10000, len(eval_qs)))

summary = {"n_questions": len(eval_qs), "unit_router_top1_pct": round(unit_top1 / len(eval_qs) * 100, 1), "evaluations": []}

for mode, label in [("fixed", "FIXED WINDOW [p-3, p+1]"), ("span", "EXACT LESSON-SPAN GROUND TRUTH")]:
    m_raw = evaluate_all(raw_chunks, lambda q: np.array(bm25_raw.get_scores(std_tokenize(q))), False, mode)
    m_rrf = evaluate_all(clean_chunks, lambda q: base_rrf(q)[0], False, mode)
    m_auto = evaluate_all(clean_chunks, score_auto_unit_rrf, False, mode)
    m_scop = evaluate_all(clean_chunks, score_scoped_unit_rrf, True, mode)

    print(f"\n=== {label} (n={len(eval_qs)}) ===")
    print(f"{'System':<36} {'R@1':>6} {'R@3':>6} {'R@5':>6} {'MRR':>7} {'p(vs Raw)':>10}")
    print("-" * 76)
    for sys_name, m in [
        ("A: Raw PDF + Std BM25", m_raw),
        ("H: Global Tri-Modal RRF", m_rrf),
        ("I: Auto Unit-Routed RRF (Ours)", m_auto),
        ("J: App Unit-Scoped RRF (Ours)", m_scop),
    ]:
        d_mrr = m["mrr"][boot_idx].mean(axis=1) - m_raw["mrr"][boot_idx].mean(axis=1)
        p_val = 1.0 if sys_name.startswith("A:") else float(np.mean(d_mrr <= 0))
        ci = np.percentile(d_mrr, [2.5, 97.5])
        print(f"{sys_name:<36} {m['r1'].mean()*100:5.1f}% {m['r3'].mean()*100:5.1f}% {m['r5'].mean()*100:5.1f}% {m['mrr'].mean():7.3f} {p_val:10.4f}")
        summary["evaluations"].append({
            "window_mode": mode,
            "system": sys_name,
            "r1": round(float(m["r1"].mean() * 100), 1),
            "r3": round(float(m["r3"].mean() * 100), 1),
            "r5": round(float(m["r5"].mean() * 100), 1),
            "mrr": round(float(m["mrr"].mean()), 3),
            "delta_mrr_vs_raw": round(float(m["mrr"].mean() - m_raw["mrr"].mean()), 3),
            "mrr_95_ci": [round(float(ci[0]), 3), round(float(ci[1]), 3)],
            "p_value_mrr": round(p_val, 4),
        })

with open("results/hierarchical_rag_benchmark.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
