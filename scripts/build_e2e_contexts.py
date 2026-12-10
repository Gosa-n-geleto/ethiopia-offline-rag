import json, re
import numpy as np
import pymupdf
from rank_bm25 import BM25Okapi

with open("data/processed/chem_full_chunks.jsonl", encoding="utf-8") as f:
    clean_chunks = [json.loads(line) for line in f]

with open("data/processed/chem_full_eval_questions.jsonl", encoding="utf-8") as f:
    q_map = {q["qid"]: q for q in (json.loads(line) for line in f)}

# Reconstruct leak-free raw PyMuPDF chunks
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

def std_tok(text):
    return re.findall(r"[a-z0-9]+", text.lower())

def chem_tok(text):
    t = re.sub(r"\b([a-z0-9]+)\s*([+-])\b", r"\1\2", text.lower())
    out = []
    for tok in re.findall(r"[a-z0-9]+[+-]?|[+-]", t):
        if tok and tok not in STOPWORDS:
            out.append(tok)
            if tok.endswith(("+", "-")) and len(tok) > 2:
                out.append(tok[:-1])
    return out

def featurize(text):
    toks = chem_tok(text)
    feats = list(toks)
    for tok in toks:
        if tok.isalpha() and len(tok) >= 5:
            feats.extend(f"c:{tok[i:i+4]}" for i in range(len(tok) - 3))
    return feats

bm25_raw = BM25Okapi([std_tok(c["text"]) for c in raw_chunks])
bm25_sec = BM25Okapi([chem_tok(c["section"] + " " + c["section"]) + chem_tok(c["text"]) for c in clean_chunks])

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

def retrieve_both(q_text, k=3):
    raw_idx = np.argsort(-np.array(bm25_raw.get_scores(std_tok(q_text))))[:k]
    raw_ctx = "\n---\n".join(f"[Page {raw_chunks[i]['pdf_page']}]\n{raw_chunks[i]['text']}" for i in raw_idx)

    s_bm = np.array(bm25_sec.get_scores(chem_tok(q_text)), dtype=np.float32)
    qv = np.zeros(V, dtype=np.float32)
    for ft in featurize(q_text):
        idx = vocab.get(ft)
        if idx is not None:
            qv[idx] += 1.0
    qv_w = np.log1p(qv) * idf
    qv_norm = qv_w / (np.linalg.norm(qv_w) + 1e-9)
    q_lsa = qv_w @ proj16
    q_lsa /= np.linalg.norm(q_lsa) + 1e-9

    fused = np.zeros(N, dtype=np.float32)
    for scores, w in [(s_bm, 1.2), (tfidf_norm @ qv_norm, 1.0), (doc_lsa16 @ q_lsa, 0.8)]:
        rk = np.empty(N, dtype=np.float32)
        rk[np.argsort(-scores)] = np.arange(1, N + 1, dtype=np.float32)
        fused += w / (20.0 + rk)

    sims = unit_centroids @ qv_norm
    probs = np.exp((sims - sims.max()) / 0.08)
    probs /= probs.sum()
    edge_scores = fused * np.array([1.0 + 1.5 * probs[u - 1] for u in chunk_units], dtype=np.float32)
    edge_idx = np.argsort(-edge_scores)[:k]
    edge_ctx = "\n---\n".join(f"[{clean_chunks[i]['section']} | Page {clean_chunks[i]['pdf_page']}]\n{clean_chunks[i]['text']}" for i in edge_idx)
    max_lex = float(s_bm.max())
    return raw_ctx, edge_ctx, max_lex
specs = [
    ("u1_p36_q1", [[1.29]]),
    ("u1_p36_q2", [[2.87]]),
    ("u1_p36_q3", [[2.42, 2.33]]),
    ("u1_p39_q1", [[10.93]]),
    ("u1_p42_q1", [[4.92]]),
    ("u1_p42_q2", [[2.72]]),
    ("u1_p46_q1", [[4.74]]),
    ("u2_p91_q1", [[9.13], [4.56]]),
    ("u2_p91_q2", [[1.78], [0.342, 342.0]]),
    ("u2_p91_q3", [[6.72]]),
    ("u2_p93_q1", [[215.7]]),
    ("u2_p93_q2", [[21.57], [6.54], [3.72]]),
    ("u2_p126_q2", [[1.07]]),
    ("u4_p231_q3", [[14.5], [85.5]]),
]

oos_questions = [
    "Derive the escape velocity of a satellite orbiting Earth at altitude h using Newton's law of gravitation.",
    "State Faraday's law of electromagnetic induction and calculate the induced EMF in a 50-turn coil.",
    "Explain the difference between mitosis and meiosis during eukaryotic cell division.",
    "Calculate the de Broglie wavelength of an electron moving at 2.5 x 10^6 m/s.",
    "Describe the light-dependent reactions of photosynthesis inside the thylakoid membrane.",
    "Find the eigenvalues and eigenvectors of a 2x2 symmetric matrix [[4, 1], [1, 3]].",
    "Explain Bernoulli's principle and compute fluid pressure drop in a Venturi tube.",
    "Describe the role of messenger RNA and ribosomes during protein translation.",
    "Calculate the period of a simple pendulum of length 1.2 meters on Earth.",
    "Explain how Snell's law governs total internal reflection in optical fibers.",
]

cases = []
for qid, targets in specs:
    qt = re.sub(r"\s+1\.3\s+At the end of this subunit.*$", "", q_map[qid]["question"]).strip()
    raw_c, edge_c, max_bm = retrieve_both(qt, k=3)
    cases.append({"qid": qid, "unit": q_map[qid]["unit"], "question": qt, "targets": targets, "raw_ctx": raw_c, "edge_ctx": edge_c, "max_bm25": max_bm})

oos_cases = []
for i, oq in enumerate(oos_questions, 1):
    _, edge_c, max_bm = retrieve_both(oq, k=3)
    oos_cases.append({"qid": f"oos_{i:02d}", "question": oq, "edge_ctx": edge_c, "max_bm25": max_bm})

with open("data/processed/e2e_exam_cases.json", "w", encoding="utf-8") as f:
    json.dump({"in_scope": cases, "out_of_scope": oos_cases}, f, indent=2)
print(f"Prepared {len(cases)} quantitative exam cases and {len(oos_cases)} out-of-scope cases.")
