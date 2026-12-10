import json
import re
import numpy as np
import pymupdf
from rank_bm25 import BM25Okapi

with open("data/processed/chem_lessons.jsonl", encoding="utf-8") as f:
    clean_lessons = [json.loads(line) for line in f]

with open("data/processed/chem_chunks.jsonl", encoding="utf-8") as f:
    clean_chunks = [json.loads(line) for line in f]

with open("data/processed/chem_eval_questions.jsonl", encoding="utf-8") as f:
    eval_qs = [q for q in (json.loads(line) for line in f) if q["target_pdf_pages"]]

# Build System A raw chunks
doc = pymupdf.open("data/raw/grade12_chemistry.pdf")
ex_stop = re.compile(r"^\s*(Review\s+Exercise|Exercise\s+\d+\.\d+)", re.I)
raw_chunks = []
for p in clean_lessons:
    raw_txt = doc[p["pdf_page"] - 1].get_text("text")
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
            raw_chunks.append({"pdf_page": p["pdf_page"], "text": "\n".join(buf)})
            buf, buf_len = buf[-2:], sum(len(x) + 1 for x in buf[-2:])
    if buf:
        raw_chunks.append({"pdf_page": p["pdf_page"], "text": "\n".join(buf)})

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
k = min(64, len(S))
proj = Vt[:k].T * S[:k]
doc_dense = U[:, :k] * S[:k]
doc_dense /= np.linalg.norm(doc_dense, axis=1, keepdims=True) + 1e-9

def score_e(q):
    s_lex = np.array(bm25_d.get_scores(chem_tokenize(q)), dtype=np.float32)
    q_vec = np.zeros(V, dtype=np.float32)
    for ft in featurize(q):
        idx = vocab.get(ft)
        if idx is not None:
            q_vec[idx] += 1.0
    q_emb = (np.log1p(q_vec) * idf) @ proj
    q_emb /= np.linalg.norm(q_emb) + 1e-9
    s_den = doc_dense @ q_emb
    if s_lex.max() > s_lex.min():
        s_lex = (s_lex - s_lex.min()) / (s_lex.max() - s_lex.min())
    if s_den.max() > s_den.min():
        s_den = (s_den - s_den.min()) / (s_den.max() - s_den.min())
    return 0.65 * s_lex + 0.35 * s_den

formula_pat = re.compile(r"([A-Z][a-z]?\d|\b(ph|poh|ka|kb|kw|emf)\b|\d+\.\d+)")
formula_qs = [q for q in eval_qs if formula_pat.search(q["question"])]
concept_qs = [q for q in eval_qs if not formula_pat.search(q["question"])]

systems = [
    ("A: Raw + Std BM25", raw_chunks, lambda q: np.array(bm25_a.get_scores(std_tokenize(q)))),
    ("B: Clean + Std BM25", clean_chunks, lambda q: np.array(bm25_b.get_scores(std_tokenize(q)))),
    ("C: Flat Chem-BM25", clean_chunks, lambda q: np.array(bm25_c.get_scores(chem_tokenize(q)))),
    ("D: Section Chem-BM25", clean_chunks, lambda q: np.array(bm25_d.get_scores(chem_tokenize(q)))),
    ("E: Hybrid (Sec+LSA)", clean_chunks, score_e),
]

def eval_subset(qs, chunks_ref, score_fn):
    r1 = r3 = r5 = 0
    mrr = 0.0
    for q in qs:
        ex_p = q["exercise_pdf_page"]
        gold = set(range(max(11, ex_p - 3), ex_p + 2))
        ranked = np.argsort(-score_fn(q["question"]))[:5]
        pages = [chunks_ref[i]["pdf_page"] for i in ranked]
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
    n = len(qs)
    return {
        "r1": round(r1 / n * 100, 1),
        "r3": round(r3 / n * 100, 1),
        "r5": round(r5 / n * 100, 1),
        "mrr": round(mrr / n, 3),
    }

output = {"formula_n": len(formula_qs), "concept_n": len(concept_qs), "breakdown": []}
for label, subset in [(f"FORMULA/QUANTITATIVE (n={len(formula_qs)})", formula_qs), (f"CONCEPTUAL/DEFINITION (n={len(concept_qs)})", concept_qs)]:
    print(f"\n=== {label} [Worked-Example Window] ===")
    print(f"{'System':<24} {'R@1':>6} {'R@3':>6} {'R@5':>6} {'MRR':>7}")
    print("-" * 54)
    for name, ch, fn in systems:
        m = eval_subset(subset, ch, fn)
        output["breakdown"].append({"category": label, "system": name, **m})
        print(f"{name:<24} {m['r1']:>5.1f}% {m['r3']:>5.1f}% {m['r5']:>5.1f}% {m['mrr']:>7.3f}")

with open("results/query_type_breakdown.json", "w", encoding="utf-8") as f:
    json.dump(output, f, indent=2)
