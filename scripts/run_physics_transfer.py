import json, os, re, time
import numpy as np
import psutil
import pymupdf
from rank_bm25 import BM25Okapi

doc = pymupdf.open("data/raw/grade12_physics.pdf")
n_pages = len(doc)

SUP_MAP = str.maketrans("0123456789+-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻")
SUB_MAP = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")

def extract_two_pass(page):
    d = page.get_text("dict")
    lines_out, repaired = [], 0
    for b in d.get("blocks", []):
        if b.get("type") != 0:
            continue
        for ln in b.get("lines", []):
            spans = [s for s in ln.get("spans", []) if s.get("text", "").strip()]
            if not spans:
                continue
            sizes = sorted(s["size"] for s in spans)
            med_sz = sizes[len(sizes) // 2]
            y_tops = sorted(s["bbox"][1] for s in spans)
            med_y = y_tops[len(y_tops) // 2]
            parts = []
            for s in spans:
                txt = s["text"]
                if s["size"] < med_sz * 0.84 and len(txt.strip()) <= 5:
                    dy = s["bbox"][1] - med_y
                    tok = txt.strip()
                    if dy < -1.2 and re.fullmatch(r"[0-9+-]+", tok):
                        parts.append(tok.translate(SUP_MAP))
                        repaired += 1
                        continue
                    elif dy > 1.5 and re.fullmatch(r"[0-9]+", tok):
                        parts.append(tok.translate(SUB_MAP))
                        repaired += 1
                        continue
                parts.append(txt)
            joined = re.sub(r"\s+", " ", "".join(parts)).strip()
            if joined:
                lines_out.append(joined)
    return "\n".join(lines_out), repaired

WORD_NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
unit_hdr = re.compile(r"^\s*(?:Unit|UNIT)\s+(\d+|one|two|three|four|five)\b", re.I)
sec_hdr = re.compile(r"^\s*(\d+\.\d+)\s*([A-Z][A-Za-z0-9\s,\-\(\)/:&']{3,85})$")
eou_hdr = re.compile(r"^\s*(?:Unit\s+\d+\s+)?(?:End[\s\-]+of[\s\-]+Unit|Review\s+(?:Questions?|Exercises?)|Unit\s+\d+\s+Review)\b", re.I)
sec_ex_hdr = re.compile(r"^\s*(?:Exercise\s+\d+\.\d+|Conceptual\s+Questions?|Practice\s+Problems?|Check\s+Your\s+Understanding|Self[\s\-]+(?:Test|Check))\b", re.I)
q_start = re.compile(r"^\s*(?:Q\s*)?(\d{1,2})[\.\)]\s*(.{20,})")
opt_line = re.compile(r"^\s*[A-Da-d][\.\)]\s+")

cur_u, cur_sec = 1, "1.1 Introduction"
ex_mode, cur_q = None, None  # None | "section" | "unit"
in_ex_raw = False
raw_chunks, clean_chunks, eval_qs = [], [], []
total_repaired = 0

for p0 in range(n_pages):
    p1 = p0 + 1
    raw_txt = doc[p0].get_text("text")
    clean_txt, rep = extract_two_pass(doc[p0])
    total_repaired += rep

    kept_clean = []
    for ln in clean_txt.splitlines():
        m_u = unit_hdr.match(ln)
        if m_u and len(ln) < 70:
            if cur_q and len(cur_q["question"]) >= 25:
                eval_qs.append(cur_q)
                cur_q = None
            raw_u = m_u.group(1).lower()
            cur_u = int(raw_u) if raw_u.isdigit() else WORD_NUM[raw_u]
            cur_sec = f"{cur_u}.1 Unit {cur_u} Overview"
            ex_mode = None
            continue

        m_s = sec_hdr.match(ln)
        if (
            m_s
            and int(m_s.group(1).split(".")[0]) == cur_u
            and len(ln.split()) <= 13
            and not ln.rstrip().endswith((".", "?", ";", ":"))
            and not eou_hdr.search(ln)
            and not sec_ex_hdr.search(ln)
        ):
            if cur_q and len(cur_q["question"]) >= 25:
                eval_qs.append(cur_q)
                cur_q = None
            cur_sec = f"{m_s.group(1)} {m_s.group(2).strip()}"
            ex_mode = None
            kept_clean.append(ln)
            continue

        if eou_hdr.match(ln) and len(ln) < 75:
            if cur_q and len(cur_q["question"]) >= 25:
                eval_qs.append(cur_q)
                cur_q = None
            ex_mode = "unit"
            continue

        if sec_ex_hdr.match(ln) and len(ln) < 75:
            if cur_q and len(cur_q["question"]) >= 25:
                eval_qs.append(cur_q)
                cur_q = None
            ex_mode = "section"
            continue

        if ex_mode is not None:
            if opt_line.match(ln):
                continue
            m_q = q_start.match(ln)
            if m_q and not m_q.group(2)[0].isdigit():
                if cur_q and len(cur_q["question"]) >= 25:
                    eval_qs.append(cur_q)
                cur_q = {"unit": cur_u, "section": cur_sec, "scope": ex_mode, "pdf_page": p1, "question": m_q.group(2).strip()}
            elif cur_q and not re.match(r"^\s*(?:Unit|UNIT|Part\s+[IVX]+|Summary|Key\s+Terms)\b", ln, re.I):
                cur_q["question"] += " " + ln.strip()
        else:
            kept_clean.append(ln)

    kept_raw = []
    for ln in raw_txt.splitlines():
        if unit_hdr.match(ln) or (sec_hdr.match(ln) and len(ln.split()) <= 13 and not eou_hdr.search(ln) and not sec_ex_hdr.search(ln)):
            in_ex_raw = False
        if (eou_hdr.match(ln) or sec_ex_hdr.match(ln)) and len(ln) < 75:
            in_ex_raw = True
        if not in_ex_raw and ln.strip():
            kept_raw.append(ln.strip())

    for src_lines, dest in [(kept_raw, raw_chunks), (kept_clean, clean_chunks)]:
        buf, blen = [], 0
        for ln in src_lines:
            buf.append(ln)
            blen += len(ln) + 1
            if blen >= 800:
                dest.append({"unit": cur_u, "section": cur_sec, "pdf_page": p1, "text": "\n".join(buf)})
                buf, blen = buf[-2:], sum(len(x) + 1 for x in buf[-2:])
        if buf:
            dest.append({"unit": cur_u, "section": cur_sec, "pdf_page": p1, "text": "\n".join(buf)})

if cur_q and len(cur_q["question"]) >= 25:
    eval_qs.append(cur_q)

sec_counts = {}
for c in clean_chunks:
    sec_counts[c["section"]] = sec_counts.get(c["section"], 0) + 1

valid_qs = [
    q for q in eval_qs
    if sec_counts.get(q["section"], 0) >= 2
    and 28 <= len(q["question"]) <= 450
    and ("?" in q["question"] or re.search(r"\b(calculate|determine|find|state|explain|derive|what|how|why|define|compare|show|which)\b", q["question"], re.I))
]
sec_qs = [q for q in valid_qs if q["scope"] == "section"]
units_found = sorted({c["unit"] for c in clean_chunks})

STOP = {"the","of","and","to","in","a","is","are","for","that","as","with","on","by","be","an","or","at","from","this","which","what","how","calculate","following","each"}
def std_tok(t): return re.findall(r"[a-z0-9]+", t.lower())
def phys_tok(t):
    return [w for w in re.findall(r"[a-z0-9⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻₀₁₂₃₄₅₆₇₈₉]+", t.lower()) if w not in STOP]
def featurize(t):
    toks = phys_tok(t)
    fs = list(toks)
    for w in toks:
        if w.isalpha() and len(w) >= 5:
            fs.extend(f"c:{w[i:i+4]}" for i in range(len(w) - 3))
    return fs

proc = psutil.Process(os.getpid())
bm25_raw = BM25Okapi([std_tok(c["text"]) for c in raw_chunks])
bm25_sec = BM25Okapi([phys_tok(c["section"] + " " + c["section"] + " " + c["text"]) for c in clean_chunks])

doc_feats = [featurize(c["section"] + " " + c["section"] + " " + c["text"]) for c in clean_chunks]
df = {}
for fs in doc_feats:
    for ft in set(fs):
        df[ft] = df.get(ft, 0) + 1
kept_ft = [ft for ft, cnt in df.items() if cnt >= 2]
vocab = {ft: i for i, ft in enumerate(kept_ft)}
N, V = len(clean_chunks), len(vocab)
idf = np.array([np.log((N + 1) / (df[ft] + 1)) + 1.0 for ft in kept_ft], dtype=np.float32)

tfidf = np.zeros((N, V), dtype=np.float32)
for i, fs in enumerate(doc_feats):
    for ft in fs:
        idx = vocab.get(ft)
        if idx is not None:
            tfidf[i, idx] += 1.0
tfidf = np.log1p(tfidf) * idf
tfidf_norm = tfidf / (np.linalg.norm(tfidf, axis=1, keepdims=True) + 1e-9)

k_svd = min(16, min(N, V) - 1)
U, S, Vt = np.linalg.svd(tfidf, full_matrices=False)
proj = (Vt[:k_svd].T * S[:k_svd]).astype(np.float32)
doc_lsa = (U[:, :k_svd] * S[:k_svd]).astype(np.float32)
doc_lsa /= np.linalg.norm(doc_lsa, axis=1, keepdims=True) + 1e-9

u_to_idx = {u: i for i, u in enumerate(units_found)}
chunk_u_idx = np.array([u_to_idx[c["unit"]] for c in clean_chunks])
centroids = np.zeros((len(units_found), V), dtype=np.float32)
for u, ui in u_to_idx.items():
    cent = tfidf_norm[chunk_u_idx == ui].mean(axis=0)
    centroids[ui] = cent / (np.linalg.norm(cent) + 1e-9)

ram_mb = round(proc.memory_info().rss / (1024 * 1024), 1)

def eval_subset(qset, mode, level="unit"):
    r1, r3, r5, mrrs, lats = [], [], [], [], []
    for q in qset:
        t0 = time.perf_counter()
        if mode == "raw":
            scores = np.array(bm25_raw.get_scores(std_tok(q["question"])))
            order = np.argsort(-scores)
            retrieved = [raw_chunks[i][level] for i in order[:5]]
        else:
            s_bm = np.array(bm25_sec.get_scores(phys_tok(q["question"])), dtype=np.float32)
            qv = np.zeros(V, dtype=np.float32)
            for ft in featurize(q["question"]):
                idx = vocab.get(ft)
                if idx is not None:
                    qv[idx] += 1.0
            qv_w = np.log1p(qv) * idf
            qv_n = qv_w / (np.linalg.norm(qv_w) + 1e-9)
            ql = qv_w @ proj
            ql /= np.linalg.norm(ql) + 1e-9
            fused = np.zeros(N, dtype=np.float32)
            for sc, w in [(s_bm, 1.2), (tfidf_norm @ qv_n, 1.0), (doc_lsa @ ql, 0.8)]:
                rk = np.empty(N, dtype=np.float32)
                rk[np.argsort(-sc)] = np.arange(1, N + 1, dtype=np.float32)
                fused += w / (20.0 + rk)
            sims = centroids @ qv_n
            probs = np.exp((sims - sims.max()) / 0.08)
            probs /= probs.sum()
            scores = fused * (1.0 + 1.5 * probs[chunk_u_idx])
            order = np.argsort(-scores)
            retrieved = [clean_chunks[i][level] for i in order[:5]]
        lats.append((time.perf_counter() - t0) * 1000.0)
        hits = [i + 1 for i, val in enumerate(retrieved) if val == q[level]]
        r1.append(float(1 in hits))
        r3.append(float(any(h <= 3 for h in hits)))
        r5.append(float(len(hits) > 0))
        mrrs.append(1.0 / hits[0] if hits else 0.0)
    return {
        "r1": round(float(np.mean(r1)) * 100, 1),
        "r3": round(float(np.mean(r3)) * 100, 1),
        "r5": round(float(np.mean(r5)) * 100, 1),
        "mrr": round(float(np.mean(mrrs)), 3),
        "mrr_list": mrrs,
        "p50_ms": round(float(np.percentile(lats, 50)), 2),
    }

u_raw = eval_subset(valid_qs, "raw", "unit")
u_edge = eval_subset(valid_qs, "edge", "unit")
rng = np.random.default_rng(42)
diffs = np.array(u_edge["mrr_list"]) - np.array(u_raw["mrr_list"])
boot = [np.mean(rng.choice(diffs, size=len(diffs), replace=True)) for _ in range(5000)]
p_val = float(np.mean(np.array(boot) <= 0.0))

print(f"=== LEAK-FREE ZERO-SHOT PHYSICS TRANSFER (All Qs n={len(valid_qs)}, Section Qs n={len(sec_qs)}, RAM={ram_mb} MB) ===")
print(f"{'System (Unit-Level Grounding)':<34} {'R@1':>6} {'R@3':>6} {'R@5':>6} {'MRR':>7} {'p50(ms)':>8}")
print("-" * 70)
print(f"{'A: Raw PDF + Std BM25':<34} {u_raw['r1']:5.1f}% {u_raw['r3']:5.1f}% {u_raw['r5']:5.1f}% {u_raw['mrr']:7.3f} {u_raw['p50_ms']:8.2f}")
print(f"{'I: Edge Unit-Routed RRF (Ours)':<34} {u_edge['r1']:5.1f}% {u_edge['r3']:5.1f}% {u_edge['r5']:5.1f}% {u_edge['mrr']:7.3f} {u_edge['p50_ms']:8.2f}")
print(f"Bootstrap dMRR = {np.mean(diffs):+.3f} (p = {p_val:.4f})")

s_raw = eval_subset(sec_qs, "raw", "section") if sec_qs else None
s_edge = eval_subset(sec_qs, "edge", "section") if sec_qs else None
if s_raw and s_edge:
    print(f"\nSection-Linked Exercises (n={len(sec_qs)}): Raw MRR={s_raw['mrr']:.3f} (R@1={s_raw['r1']}%) -> Edge MRR={s_edge['mrr']:.3f} (R@1={s_edge['r1']}%)")

del u_raw["mrr_list"], u_edge["mrr_list"]
if s_raw: del s_raw["mrr_list"]
if s_edge: del s_edge["mrr_list"]

with open("results/physics_zero_shot_transfer.json", "w", encoding="utf-8") as f:
    json.dump({
        "n_eval_unit": len(valid_qs), "n_eval_section": len(sec_qs), "n_pages": n_pages,
        "n_units": len(units_found), "n_sections": len(sec_counts), "repaired_spans": total_repaired,
        "ram_mb": ram_mb, "unit_raw_bm25": u_raw, "unit_edge_rrf": u_edge,
        "section_raw_bm25": s_raw, "section_edge_rrf": s_edge,
        "dmrr_unit": round(float(np.mean(diffs)), 3), "p_value_unit": round(p_val, 4)
    }, f, indent=2)

print("\n=== ALL RESULTS FILES READY FOR PAPER ===")
for fn in sorted(os.listdir("results")):
    with open(os.path.join("results", fn), encoding="utf-8") as f:
        print(f"  {fn}: {json.dumps(json.load(f))[:130]}...")
