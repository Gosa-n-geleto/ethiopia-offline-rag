import gc, json, math, os, pickle, re, time
import numpy as np
import pymupdf
import psutil
from rank_bm25 import BM25Okapi

STOP = set("the a an of to in for on with at by from is are was were be been being as that this these those which what who how why when where can could should would may might will do does did have has had it its their there they we you our your and or but if then than so not no into onto over under about between through during before after".split())
PAT_Q = re.compile(r"^\s*(?:\d{1,2}[\.\)]\s+|[\?\u2022]\s+)(.{28,260})")

def tok_eq(text):
    t = re.sub(r"([A-Za-z0-9]+)\s*([+-])(?=\s|$|[,\.;\)])", r"\1\2", text)
    raw = re.findall(r"[a-z0-9\u2070-\u207f\u2080-\u2099\u00b2\u00b3\u00b9]+[+-]?", t.lower())
    out = []
    for w in raw:
        if w in STOP or len(w) <= 1:
            continue
        out.append(w)
    return out

def fast_chunks_and_qs(pdf_path, tag, max_q=75):
    doc = pymupdf.open(pdf_path)
    n_pages = len(doc)
    chunks, qs = [], []
    seen = set()
    for pno in range(5, n_pages):
        txt = doc[pno].get_text("text")
        lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
        body = []
        for ln in lines:
            mq = PAT_Q.match(ln)
            if mq and len(qs) < max_q * 3:
                qtxt = re.sub(r"\s+", " ", mq.group(1)).strip()
                if len(re.findall(r"[A-Za-z]{3,}", qtxt)) >= 6 and ("?" in qtxt or qtxt.lower().startswith(("what", "why", "how", "explain", "define", "list", "describe", "calculate", "find", "state", "compare", "distinguish", "identify"))):
                    k = qtxt[:40].lower()
                    if k not in seen:
                        seen.add(k)
                        qs.append({"source": tag, "page": pno + 1, "text": qtxt})
                        continue
            body.append(ln)
        joined = "\n".join(body)
        for start in range(0, len(joined), 700):
            seg = joined[start:start + 850].strip()
            if len(seg) >= 140:
                chunks.append({"source": tag, "page": pno + 1, "text": seg})
    doc.close()
    if len(qs) > max_q:
        idx = np.linspace(0, len(qs) - 1, max_q, dtype=int)
        qs = [qs[i] for i in idx]
    return n_pages, chunks, qs

def build_index(chunks, max_vocab=5000):
    t0 = time.perf_counter()
    N = len(chunks)
    toks = [tok_eq(c["text"]) for c in chunks]
    bm25 = BM25Okapi(toks)
    df = {}
    for ts in toks:
        for w in set(ts):
            df[w] = df.get(w, 0) + 1
    vocab_items = sorted(((cnt, w) for w, cnt in df.items() if cnt >= 2), reverse=True)[:max_vocab]
    vocab = {w: i for i, (_, w) in enumerate(vocab_items)}
    V = len(vocab)
    idf = np.zeros(V, dtype=np.float32)
    for w, i in vocab.items():
        idf[i] = math.log((N + 1.0) / (df[w] + 1.0)) + 1.0
    X = np.zeros((N, V), dtype=np.float32)
    for i, ts in enumerate(toks):
        cnts = {}
        for w in ts:
            j = vocab.get(w)
            if j is not None:
                cnts[j] = cnts.get(j, 0) + 1
        for j, c in cnts.items():
            X[i, j] = (1.0 + math.log(c)) * idf[j]
    X /= (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    build_s = round(time.perf_counter() - t0, 3)
    return bm25, vocab, idf, X, build_s

def score_conf(q, bm25, vocab, idf, X):
    ts = tok_eq(q)
    if not ts:
        return 0.0, 0.0, 0.0
    s_bm = float(np.max(bm25.get_scores(ts)))
    v = np.zeros(len(vocab), dtype=np.float32)
    cnts = {}
    for w in ts:
        j = vocab.get(w)
        if j is not None:
            cnts[j] = cnts.get(j, 0) + 1
    for j, c in cnts.items():
        v[j] = (1.0 + math.log(c)) * idf[j]
    n = float(np.linalg.norm(v))
    s_tf = float(np.max(X @ (v / (n + 1e-8)))) if n > 0 else 0.0
    # Unnormalized hybrid confidence
    c_hyb = 0.65 * (s_bm / 20.0) + 0.35 * s_tf
    return c_hyb, s_bm, s_tf

def compute_auroc(pos_scores, neg_scores):
    y = np.array([1] * len(pos_scores) + [0] * len(neg_scores))
    s = np.array(list(pos_scores) + list(neg_scores), dtype=np.float64)
    order = np.argsort(-s)
    y = y[order]
    tps = np.cumsum(y)
    fps = np.cumsum(1 - y)
    tpr = tps / max(1, tps[-1])
    fpr = fps / max(1, fps[-1])
    auroc = float(np.trapezoid(tpr, fpr))
    # Find threshold maximizing Youden J (TPR - FPR)
    j_idx = int(np.argmax(tpr - fpr))
    best_tau = float(s[order[j_idx]])
    return round(auroc, 4), round(best_tau, 4), round(float(tpr[j_idx] * 100), 1), round(float((1 - fpr[j_idx]) * 100), 1)

# 1. Load 4-book Grade 12 STEM + English & ICT hard distractors
stem_paths = [
    ("g12_chem", "data/raw/grade12_chemistry.pdf"),
    ("g12_phys", "data/raw/grade12_physics.pdf"),
    ("g12_bio", "data/raw/grade12_biology.pdf"),
    ("g12_math", "data/raw/grade12_mathematics.pdf"),
]
extra_paths = [
    ("g11_chem", "data/raw/extra_grades/grade11_chemistry.pdf"),
    ("g11_phys", "data/raw/extra_grades/grade11_physics.pdf"),
    ("g9_bio", "data/raw/extra_grades/grade9_biology.pdf"),
    ("g9_math", "data/raw/extra_grades/grade9_mathematics.pdf"),
]
oos_paths = [
    ("g12_english", "data/raw/grade12_english.pdf"),
    ("g12_ict", "data/raw/grade12_ict.pdf"),
]

book_cache = {}
for tag, fp in stem_paths + extra_paths + oos_paths:
    pg, ch, qs = fast_chunks_and_qs(fp, tag, max_q=65)
    book_cache[tag] = {"pages": pg, "chunks": ch, "qs": qs}

# Abstention evaluation on 4-book STEM vs Grade 12 English & ICT
stem_chunks = [c for tag, _ in stem_paths for c in book_cache[tag]["chunks"]]
stem_qs = [q for tag, _ in stem_paths for q in book_cache[tag]["qs"]]
eng_qs = book_cache["g12_english"]["qs"]
ict_qs = book_cache["g12_ict"]["qs"]

bm4, v4, idf4, X4, _ = build_index(stem_chunks, max_vocab=6000)
pos_c = [score_conf(q["text"], bm4, v4, idf4, X4)[0] for q in stem_qs]
eng_c = [score_conf(q["text"], bm4, v4, idf4, X4)[0] for q in eng_qs]
ict_c = [score_conf(q["text"], bm4, v4, idf4, X4)[0] for q in ict_qs]

auc_all, tau_all, tpr_all, tnr_all = compute_auroc(pos_c, eng_c + ict_c)
auc_eng, _, _, _ = compute_auroc(pos_c, eng_c)
auc_ict, _, _, _ = compute_auroc(pos_c, ict_c)

abstention = {
    "n_in_scope_stem": len(stem_qs),
    "n_oos_english": len(eng_qs),
    "n_oos_ict": len(ict_qs),
    "mean_conf_stem": round(float(np.mean(pos_c)), 3),
    "mean_conf_english": round(float(np.mean(eng_c)), 3),
    "mean_conf_ict": round(float(np.mean(ict_c)), 3),
    "auroc_combined": auc_all,
    "auroc_vs_english": auc_eng,
    "auroc_vs_ict": auc_ict,
    "best_tau": tau_all,
    "in_scope_accept_pct": tpr_all,
    "oos_abstain_pct": tnr_all,
}
print(f"=== ABSTENTION (In-Scope STEM n={len(stem_qs)} vs G12 English n={len(eng_qs)} + ICT n={len(ict_qs)}) ===")
print(f"AUROC Combined={auc_all} (vs Eng={auc_eng}, vs ICT={auc_ict}) | tau={tau_all} | Accept={tpr_all}% | Abstain={tnr_all}%")

# 2. Multi-grade scaling stress test: 1 -> 2 -> 4 -> 6 -> 8 books
proc = psutil.Process(os.getpid())
tiers = [
    ("1 Book (G12 Chem)", ["g12_chem"]),
    ("2 Books (G12 Chem+Phys)", ["g12_chem", "g12_phys"]),
    ("4 Books (All G12 NatSci)", ["g12_chem", "g12_phys", "g12_bio", "g12_math"]),
    ("6 Books (+G11 Chem+Phys)", ["g12_chem", "g12_phys", "g12_bio", "g12_math", "g11_chem", "g11_phys"]),
    ("8 Books (+G9 Bio+Math)", ["g12_chem", "g12_phys", "g12_bio", "g12_math", "g11_chem", "g11_phys", "g9_bio", "g9_math"]),
]

scaling = []
sample_qs = stem_qs[:100]
for label, tags in tiers:
    gc.collect()
    ch = [c for t in tags for c in book_cache[t]["chunks"]]
    pgs = sum(book_cache[t]["pages"] for t in tags)
    bm, voc, idf, X, bs = build_index(ch, max_vocab=6000)
    idx_mb = round(len(pickle.dumps((voc, idf, X), protocol=4)) / (1024 * 1024), 2)
    lats = []
    for q in sample_qs:
        t0 = time.perf_counter()
        _ = score_conf(q["text"], bm, voc, idf, X)
        lats.append((time.perf_counter() - t0) * 1000.0)
    rss_mb = round(proc.memory_info().rss / (1024 * 1024), 1)
    row = {
        "tier": label, "n_books": len(tags), "pages": pgs, "chunks": len(ch),
        "build_s": bs, "index_mb": idx_mb, "rss_mb": rss_mb,
        "p50_ms": round(float(np.median(lats)), 2),
        "p95_ms": round(float(np.percentile(lats, 95)), 2),
    }
    scaling.append(row)
    print(f"[{label:26s}] pp={pgs:4d} ch={len(ch):4d} build={bs:5.2f}s idx={idx_mb:5.2f}MB RSS={rss_mb:5.1f}MB p50={row['p50_ms']:4.2f}ms p95={row['p95_ms']:4.2f}ms")

os.makedirs("results", exist_ok=True)
with open("results/pillar2_abstention_scaling.json", "w", encoding="utf-8") as f:
    json.dump({"abstention": abstention, "scaling": scaling}, f, indent=2)
print("Saved results/pillar2_abstention_scaling.json")
