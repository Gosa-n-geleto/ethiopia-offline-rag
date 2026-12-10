import json
import re
import numpy as np
import pymupdf
from rank_bm25 import BM25Okapi

with open("data/processed/chem_chunks.jsonl", encoding="utf-8") as f:
    chunks = [json.loads(line) for line in f]

with open("data/processed/chem_eval_questions.jsonl", encoding="utf-8") as f:
    in_scope_qs = [json.loads(line) for line in f]

# Extract real questions from Units 4-5 (PDF pages 222-292) as out-of-scope queries
doc = pymupdf.open("data/raw/grade12_chemistry.pdf")
q_re = re.compile(r"^(\d{1,2})\.\s+(.+)$")
oos_qs = []
for idx in range(221, 292):
    words = [w for w in doc[idx].get_text("words") if w[1] > 55 and w[3] < (doc[idx].rect.height - 45)]
    words.sort(key=lambda w: ((w[1] + w[3]) / 2.0, w[0]))
    lines = []
    for w in words:
        ymid = (w[1] + w[3]) / 2.0
        if not lines or abs(ymid - lines[-1][0]) > 5.5:
            lines.append([ymid, [w]])
        else:
            lines[-1][1].append(w)
    for _, ws in lines:
        ws.sort(key=lambda w: w[0])
        line_txt = " ".join(w[4] for w in ws).strip()
        m = q_re.match(line_txt)
        if m and len(m.group(2)) >= 30:
            oos_qs.append({"pdf_page": idx + 1, "question": m.group(2)})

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

bm25_d = BM25Okapi([chem_tokenize(c["section"] + " " + c["section"]) + chem_tokenize(c["text"]) for c in chunks])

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

def raw_confidence(q):
    bm_max = float(np.max(bm25_d.get_scores(chem_tokenize(q))))
    q_vec = np.zeros(V, dtype=np.float32)
    for ft in featurize(q):
        idx = vocab.get(ft)
        if idx is not None:
            q_vec[idx] += 1.0
    q_emb = (np.log1p(q_vec) * idf) @ proj
    q_emb /= np.linalg.norm(q_emb) + 1e-9
    den_max = float(np.max(doc_dense @ q_emb))
    return bm_max, den_max, 0.7 * (bm_max / 15.0) + 0.3 * den_max

def auroc(pos, neg):
    wins = sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))

in_scores = [raw_confidence(q["question"]) for q in in_scope_qs]
oos_scores = [raw_confidence(q["question"]) for q in oos_qs]

in_bm, in_den, in_hyb = zip(*in_scores)
oos_bm, oos_den, oos_hyb = zip(*oos_scores)

# Sweep threshold on hybrid confidence for best balanced accuracy
best_tau, best_bal = 0.0, 0.0
for tau in np.linspace(0.1, 1.5, 141):
    tpr = np.mean([s >= tau for s in in_hyb])
    tnr = np.mean([s < tau for s in oos_hyb])
    bal = 0.5 * (tpr + tnr)
    if bal > best_bal:
        best_bal = bal
        best_tau = float(tau)

tpr_opt = float(np.mean([s >= best_tau for s in in_hyb]))
tnr_opt = float(np.mean([s < best_tau for s in oos_hyb]))

summary = {
    "in_scope_n": len(in_scope_qs),
    "out_of_scope_n": len(oos_qs),
    "auroc_raw_bm25": round(auroc(in_bm, oos_bm), 3),
    "auroc_dense_lsa": round(auroc(in_den, oos_den), 3),
    "auroc_unnormalized_hybrid": round(auroc(in_hyb, oos_hyb), 3),
    "in_scope_mean_conf": round(float(np.mean(in_hyb)), 3),
    "out_of_scope_mean_conf": round(float(np.mean(oos_hyb)), 3),
    "optimal_threshold_tau": round(best_tau, 3),
    "in_scope_answered_pct": round(tpr_opt * 100, 1),
    "out_of_scope_abstained_pct": round(tnr_opt * 100, 1),
}

with open("results/abstention_benchmark.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print("\n=== OUT-OF-SCOPE ABSTENTION BENCHMARK ===")
for k_name, v in summary.items():
    print(f"  {k_name}: {v}")
