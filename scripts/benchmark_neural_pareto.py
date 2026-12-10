import json
import os
import re
import time
import numpy as np
import psutil
import pymupdf
from fastembed import TextEmbedding
from rank_bm25 import BM25Okapi

proc = psutil.Process(os.getpid())
base_ram_mb = proc.memory_info().rss / (1024 * 1024)

with open("data/processed/chem_full_chunks.jsonl", encoding="utf-8") as f:
    clean_chunks = [json.loads(line) for line in f]

with open("data/processed/chem_full_eval_questions.jsonl", encoding="utf-8") as f:
    eval_qs = [q for q in (json.loads(line) for line in f) if not q["is_review"]]

unit_starts = {1: 11, 2: 64, 3: 143, 4: 221, 5: 248}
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

# 1. Build Lightweight Edge RRF Index (No Neural Model)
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
proj16 = (Vt[:16].T * S[:16]).astype(np.float32)
doc_lsa16 = (U[:, :16] * S[:16]).astype(np.float32)
doc_lsa16 /= np.linalg.norm(doc_lsa16, axis=1, keepdims=True) + 1e-9

chunk_units = np.array([c["unit"] for c in clean_chunks])
unit_centroids = np.zeros((5, V), dtype=np.float32)
for u in range(1, 6):
    cent = tfidf_norm[chunk_units == u].mean(axis=0)
    unit_centroids[u - 1] = cent / (np.linalg.norm(cent) + 1e-9)

edge_ram_mb = round(proc.memory_info().rss / (1024 * 1024), 1)

def score_edge_rrf(q, r0=20.0, lam=1.5):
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

    sims = unit_centroids @ qv_norm
    probs = np.exp((sims - sims.max()) / 0.08)
    probs /= probs.sum()
    priors = np.array([1.0 + lam * probs[u - 1] for u in chunk_units], dtype=np.float32)
    return fused * priors

# Measure Edge RRF CPU latency
edge_lats = []
for q in eval_qs:
    t0 = time.perf_counter()
    _ = score_edge_rrf(q["question"])
    edge_lats.append((time.perf_counter() - t0) * 1000)

# 2. Load Pretrained Neural Transformer (all-MiniLM-L6-v2 via ONNX)
print("Loading sentence-transformers/all-MiniLM-L6-v2 (ONNX)...")
t_load = time.perf_counter()
embedder = TextEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
raw_doc_embs = np.array(list(embedder.embed([c["text"] for c in raw_chunks])), dtype=np.float32)
clean_doc_embs = np.array(list(embedder.embed([c["section"] + ": " + c["text"] for c in clean_chunks])), dtype=np.float32)
neural_load_s = round(time.perf_counter() - t_load, 2)
neural_ram_mb = round(proc.memory_info().rss / (1024 * 1024), 1)

# Pre-encode evaluation queries and measure single-query neural latency
q_embs = []
neural_lats = []
for q in eval_qs:
    t0 = time.perf_counter()
    qe = next(embedder.embed([q["question"]])).astype(np.float32)
    _ = clean_doc_embs @ qe
    neural_lats.append((time.perf_counter() - t0) * 1000)
    q_embs.append(qe)

def score_neuro_symbolic(idx_q, q_text, r0=20.0, lam=1.5):
    s_edge = score_edge_rrf(q_text, r0=r0, lam=lam)
    s_neu = clean_doc_embs @ q_embs[idx_q]
    order_e = np.argsort(-s_edge)
    order_n = np.argsort(-s_neu)
    rk_e = np.empty(N, dtype=np.float32)
    rk_n = np.empty(N, dtype=np.float32)
    rk_e[order_e] = np.arange(1, N + 1, dtype=np.float32)
    rk_n[order_n] = np.arange(1, N + 1, dtype=np.float32)
    return (1.2 / (r0 + rk_e)) + (1.0 / (r0 + rk_n))

def eval_sys(chunks_ref, fn, gold_mode="span"):
    r1, r3, r5, rr = [], [], [], []
    for idx_q, q in enumerate(eval_qs):
        ex_p = q["exercise_pdf_page"]
        gold = lesson_span_map[(q["unit"], ex_p)] if gold_mode == "span" else set(range(max(11, ex_p - 3), ex_p + 2))
        ranked = np.argsort(-fn(idx_q, q["question"]))[:5]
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
    return {"r1": np.array(r1), "r3": np.array(r3), "r5": np.array(r5), "mrr": np.array(rr)}

systems = [
    ("A: Raw PDF + Std BM25", raw_chunks, lambda i, q: np.array(bm25_raw.get_scores(std_tokenize(q))), edge_ram_mb, round(float(np.median(edge_lats)), 2)),
    ("N1: Raw PDF + Neural MiniLM", raw_chunks, lambda i, q: raw_doc_embs @ q_embs[i], neural_ram_mb, round(float(np.median(neural_lats)), 2)),
    ("N2: Two-Pass + Neural MiniLM", clean_chunks, lambda i, q: clean_doc_embs @ q_embs[i], neural_ram_mb, round(float(np.median(neural_lats)), 2)),
    ("I: Edge Unit-Routed RRF (Ours)", clean_chunks, lambda i, q: score_edge_rrf(q), edge_ram_mb, round(float(np.median(edge_lats)), 2)),
    ("K: Neuro-Symbolic RRF (Ours+MiniLM)", clean_chunks, score_neuro_symbolic, neural_ram_mb, round(float(np.median(edge_lats) + np.median(neural_lats)), 2)),
]

rng = np.random.default_rng(42)
boot_idx = rng.integers(0, len(eval_qs), size=(10000, len(eval_qs)))
results_out = []

for mode, title in [("fixed", "FIXED WINDOW [p-3, p+1]"), ("span", "EXACT LESSON-SPAN GROUND TRUTH")]:
    print(f"\n=== PARETO BENCHMARK: {title} (n={len(eval_qs)}) ===")
    print(f"{'System':<35} {'R@1':>6} {'R@3':>6} {'R@5':>6} {'MRR':>7} {'RAM(MB)':>8} {'p50(ms)':>8}")
    print("-" * 80)
    res_map = {}
    for name, ch, fn, ram, lat in systems:
        m = eval_sys(ch, fn, mode)
        res_map[name] = m
        row = {
            "mode": mode, "system": name,
            "r1": round(float(m["r1"].mean() * 100), 1),
            "r3": round(float(m["r3"].mean() * 100), 1),
            "r5": round(float(m["r5"].mean() * 100), 1),
            "mrr": round(float(m["mrr"].mean()), 3),
            "ram_mb": ram, "p50_ms": lat
        }
        results_out.append(row)
        print(f"{name:<35} {row['r1']:5.1f}% {row['r3']:5.1f}% {row['r5']:5.1f}% {row['mrr']:7.3f} {ram:8.1f} {lat:8.2f}")

    # Bootstrap check: Two-Pass Clean PDF vs Raw PDF on Neural MiniLM, and Neuro-Symbolic vs Neural MiniLM
    for cand, ref in [("N2: Two-Pass + Neural MiniLM", "N1: Raw PDF + Neural MiniLM"), ("K: Neuro-Symbolic RRF (Ours+MiniLM)", "N2: Two-Pass + Neural MiniLM")]:
        diff = res_map[cand]["mrr"][boot_idx].mean(axis=1) - res_map[ref]["mrr"][boot_idx].mean(axis=1)
        print(f"  Bootstrap [{cand} vs {ref}]: dMRR={diff.mean():+.3f} (p={np.mean(diff <= 0):.4f})")

with open("results/neural_pareto_benchmark.json", "w", encoding="utf-8") as f:
    json.dump({
        "edge_ram_mb": edge_ram_mb,
        "neural_ram_mb": neural_ram_mb,
        "neural_index_build_s": neural_load_s,
        "results": results_out
    }, f, indent=2)
