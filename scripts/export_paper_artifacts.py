import json
import re
import time
import numpy as np
from rank_bm25 import BM25Okapi

with open("data/processed/chem_chunks.jsonl", encoding="utf-8") as f:
    chunks = [json.loads(line) for line in f]

with open("results/bm25_ablation.json", encoding="utf-8") as f:
    bm25_res = json.load(f)
with open("results/hybrid_ablation.json", encoding="utf-8") as f:
    hyb_res = json.load(f)
with open("results/query_type_breakdown.json", encoding="utf-8") as f:
    qtype_res = json.load(f)
with open("results/adaptive_router_and_systems.json", encoding="utf-8") as f:
    sys_res = json.load(f)
with open("results/abstention_benchmark.json", encoding="utf-8") as f:
    abs_res = json.load(f)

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

formula_pat = re.compile(r"([A-Z][a-z]?\d|\b(ph|poh|ka|kb|kw|emf)\b|\d+\.\d+)")
TAU = abs_res["optimal_threshold_tau"]

def query_offline_tutor(question, top_k=3):
    t0 = time.perf_counter()
    raw_bm = np.array(bm25_d.get_scores(chem_tokenize(question)), dtype=np.float32)
    q_vec = np.zeros(V, dtype=np.float32)
    for ft in featurize(question):
        idx = vocab.get(ft)
        if idx is not None:
            q_vec[idx] += 1.0
    q_emb = (np.log1p(q_vec) * idf) @ proj
    q_emb /= np.linalg.norm(q_emb) + 1e-9
    raw_den = doc_dense @ q_emb

    conf = float(0.7 * (raw_bm.max() / 15.0) + 0.3 * raw_den.max())
    if conf < TAU:
        return {
            "question": question,
            "status": "ABSTAINED",
            "confidence": round(conf, 3),
            "threshold": TAU,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            "response": f"[Abstained: confidence {conf:.2f} < {TAU}] Topic not covered in indexed textbook units (Units 1-2)."
        }

    is_formula = bool(formula_pat.search(question))
    alpha = 0.80 if is_formula else 0.45
    s_lex = (raw_bm - raw_bm.min()) / (raw_bm.max() - raw_bm.min() + 1e-9)
    s_den = (raw_den - raw_den.min()) / (raw_den.max() - raw_den.min() + 1e-9)
    hybrid = alpha * s_lex + (1.0 - alpha) * s_den
    top_idx = np.argsort(-hybrid)[:top_k]
    citations = [
        {
            "chunk_id": chunks[i]["chunk_id"],
            "unit": chunks[i]["unit"],
            "book_page": chunks[i]["book_page"],
            "section": chunks[i]["section"],
            "excerpt": chunks[i]["text"][:160].replace("\n", " ") + "..."
        }
        for i in top_idx
    ]
    return {
        "question": question,
        "status": "ANSWERED",
        "route": f"Formula (alpha={alpha})" if is_formula else f"Conceptual (alpha={alpha})",
        "confidence": round(conf, 3),
        "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        "citations": citations
    }

demo_queries = [
    "Calculate the pH of a 0.10 M solution of acetic acid (CH3COOH) with Ka = 1.8 x 10^-5.",
    "Explain the difference between a Bronsted-Lowry acid and a Lewis acid with examples.",
    "Describe the addition polymerization mechanism used to manufacture polyethylene."
]
demo_out = [query_offline_tutor(q) for q in demo_queries]
with open("results/demo_outputs.json", "w", encoding="utf-8") as f:
    json.dump(demo_out, f, indent=2, ensure_ascii=False)

# Export LaTeX tables
tex = [
    "% Auto-generated empirical tables for Offline Equation-Aware RAG",
    "\\begin{table}[t]",
    "\\centering",
    "\\caption{Retrieval performance on Ethiopian Grade 12 Chemistry (Units 1--2, $n=33$ section-linked questions, worked-example window $[p-3, p+1]$).}",
    "\\begin{tabular}{lcccc}",
    "\\hline",
    "System Variant & R@1 (\\%) & R@3 (\\%) & R@5 (\\%) & MRR \\\\",
    "\\hline"
]
for r in hyb_res["results"]:
    if r["window"] == "[p-3, p+1]":
        tex.append(f"{r['system']} & {r['recall_at_1']:.1f} & {r['recall_at_3']:.1f} & {r['recall_at_5']:.1f} & {r['mrr']:.3f} \\\\")
for r in sys_res["retrieval"]:
    if r["window"] == "[p-3, p+1]" and "Adaptive" in r["system"]:
        tex.append(f"{r['system']} & \\textbf{{{r['r1']:.1f}}} & {r['r3']:.1f} & {r['r5']:.1f} & \\textbf{{{r['mrr']:.3f}}} \\\\")
tex.extend([
    "\\hline",
    "\\end{tabular}",
    "\\end{table}\n",
    "\\begin{table}[t]",
    "\\centering",
    "\\caption{Out-of-scope abstention ($n=70$ in-scope vs. $n=131$ Units 4--5 queries) and edge resource footprint (1,000-query benchmark).}",
    "\\begin{tabular}{lc}",
    "\\hline",
    "Metric & Value \\\\",
    "\\hline",
    f"Unnormalized Hybrid Abstention AUROC & {abs_res['auroc_unnormalized_hybrid']:.3f} \\\\",
    f"Dense-Only LSA Abstention AUROC & {abs_res['auroc_dense_lsa']:.3f} \\\\",
    f"Out-of-Scope Abstention Rate ($\\tau={abs_res['optimal_threshold_tau']:.2f}$) & {abs_res['out_of_scope_abstained_pct']:.1f}\\% \\\\",
    f"In-Scope Coverage Rate ($\\tau={abs_res['optimal_threshold_tau']:.2f}$) & {abs_res['in_scope_answered_pct']:.1f}\\% \\\\",
    f"Median / p95 Query Latency (CPU) & {sys_res['systems_profile']['p50_latency_ms']:.2f} ms / {sys_res['systems_profile']['p95_latency_ms']:.2f} ms \\\\",
    f"Serialized Index Size / Process RAM & {sys_res['systems_profile']['serialized_index_kb']:.1f} KB / {sys_res['systems_profile']['process_ram_mb']:.1f} MB \\\\",
    "\\hline",
    "\\end{tabular}",
    "\\end{table}"
])
with open("results/paper_tables.tex", "w", encoding="utf-8") as f:
    f.write("\n".join(tex) + "\n")

print("=== END-TO-END OFFLINE TUTOR VERIFICATION ===")
for d in demo_out:
    print(f"\nQ: {d['question']}")
    print(f"   Status: {d['status']} | Conf: {d['confidence']} | Latency: {d['latency_ms']} ms")
    if d["status"] == "ANSWERED":
        c1 = d["citations"][0]
        print(f"   Route: {d['route']} | Top Citation: Unit {c1['unit']}, Book p.{c1['book_page']} ({c1['section']})")
    else:
        print(f"   Output: {d['response']}")
print("\nExported LaTeX tables -> results/paper_tables.tex")
