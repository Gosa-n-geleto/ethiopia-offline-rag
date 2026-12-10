import json, math, os, re, time
import numpy as np
import pymupdf
import psutil
from rank_bm25 import BM25Okapi

SUP_MAP = str.maketrans("0123456789+-=()n", "\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079\u207a\u207b\u207c\u207d\u207e\u207f")
SUB_MAP = str.maketrans("0123456789+-=()n", "\u2080\u2081\u2082\u2083\u2084\u2085\u2086\u2087\u2088\u2089\u208a\u208b\u208c\u208d\u208e\u2099")
SCRIPT_CHARS = set("0123456789+-=()n")

PAT_UNIT = re.compile(r"\bunit\s+(\d+)\b[:\.\-\s]*(.*)", re.I)
PAT_SEC_TEXT = re.compile(r"^\s*(\d+)\.(\d+)(?:\.\d+)?\.?\s+([A-Z][A-Za-z].{2,75})")
PAT_SEC_SOLO = re.compile(r"^\s*(\d+)\.(\d+)(?:\.\d+)?\.?\s*$")
PAT_EX_START = re.compile(
    r"^\s*(?:[IVX]+\.\s*|[A-Za-z]{1,2}\s+)?(?:(?:unit\s+\d*\s*)?review\s+(?:exercise[s]?|question[s]?)|"
    r"exercise[s]?\s*\d*(?:\.\d+)?\b|end\s+of\s+unit\s+(?:questions|exercises)|"
    r"self[- ]?(?:test|check|assessment)\b|unit\s+assessment\b|check\s+your\s+understanding\b)",
    re.I,
)
PAT_UNIT_REV = re.compile(r"(?:unit\s+review|review\s+exercise|review\s+question|end\s+of\s+unit|unit\s+assessment)", re.I)
PAT_EX_EXIT = re.compile(
    r"^\s*(?:unit\s+summary|summary|glossary|key\s+terms|checklist|example\s*\d|"
    r"activity\s*\d|definition\b|theorem\b|note\s*:|solution\s*:|worked\s+example)",
    re.I,
)
PAT_QNUM = re.compile(r"^\s*(\d{1,2})[\.\)]\s+(.+)")
PAT_QNUM_SOLO = re.compile(r"^\s*(\d{1,2})[\.\)]\s*$")
PAT_QBULLET = re.compile(r"^\s*[\?\u2022\u25cf\u25aa\uf0d8\uf0b7]\s+([A-Z].+)")
PAT_SUBITEM = re.compile(r"^\s*(?:[a-fA-F][\.\)]|\(?[ivx]{1,4}\)|\d{1,2}[\.\)])\s+")
PAT_TOC_NOISE = re.compile(r"(?:\.{4,}|c{5,}|\x08)")

BOOKS = [
    ("chemistry", "Grade 12 Chemistry", "data/raw/grade12_chemistry.pdf", 5),
    ("physics", "Grade 12 Physics", "data/raw/grade12_physics.pdf", 5),
    ("biology", "Grade 12 Biology", "data/raw/grade12_biology.pdf", 6),
    ("mathematics", "Grade 12 Mathematics", "data/raw/grade12_mathematics.pdf", 5),
]

def is_toc_page(pno, raw_text):
    if pno < 3:
        return True
    if pno < 14:
        low = raw_text.lower()
        if "table of contents" in low or "\ncontents\n" in low or low.strip().startswith("contents"):
            return True
        if len(PAT_TOC_NOISE.findall(raw_text)) >= 4:
            return True
    return False

def cluster_page_lines(page):
    H = page.rect.height
    d = page.get_text("dict")
    spans, header_texts = [], []
    for blk in d.get("blocks", []):
        if blk.get("type", 0) != 0:
            continue
        for ln in blk.get("lines", []):
            for sp in ln.get("spans", []):
                txt = sp.get("text", "").strip()
                if not txt:
                    continue
                x0, y0, x1, y1 = sp["bbox"]
                if y0 < 52 or y1 > H - 40:
                    header_texts.append(txt)
                    if y0 < 38 or y1 > H - 36:
                        continue
                spans.append({"x0": x0, "y0": y0, "x1": x1, "y1": y1, "yc": 0.5 * (y0 + y1), "sz": sp["size"], "t": txt})
    if not spans:
        return [], 0, 0, [], " ".join(header_texts)

    spans.sort(key=lambda s: (s["yc"], s["x0"]))
    clusters = []
    for sp in spans:
        if not clusters or abs(sp["yc"] - clusters[-1]["yc"]) > 5.5:
            clusters.append({"yc": sp["yc"], "spans": [sp]})
        else:
            cl = clusters[-1]
            cl["spans"].append(sp)
            cl["yc"] = float(np.median([x["yc"] for x in cl["spans"]]))

    lines, sup_c, sub_c, samples = [], 0, 0, []
    for cl in clusters:
        row = sorted(cl["spans"], key=lambda s: s["x0"])
        s_med = float(np.median([s["sz"] for s in row]))
        y_base = float(np.median([s["y1"] for s in row if s["sz"] >= 0.86 * s_med] or [s["y1"] for s in row]))
        raw_join = " ".join(s["t"] for s in row)
        out = ""
        prev_x1 = None
        repaired = False
        for s in row:
            t = s["t"]
            dy = s["y1"] - y_base
            is_script = False
            if s["sz"] < 0.86 * s_med and len(t) <= 6 and set(t).issubset(SCRIPT_CHARS):
                if dy < -1.1:
                    t = t.translate(SUP_MAP); sup_c += 1; is_script = True; repaired = True
                elif dy > 1.1:
                    t = t.translate(SUB_MAP); sub_c += 1; is_script = True; repaired = True
            if prev_x1 is None:
                out = t
            else:
                gap = s["x0"] - prev_x1
                if is_script or gap < 1.6:
                    out += t
                else:
                    out += " " + t
            prev_x1 = s["x1"]
        out = re.sub(r"\s+", " ", out).strip()
        if out:
            lines.append((out, s_med))
            if repaired and len(samples) < 5 and 18 <= len(out) <= 115:
                samples.append({"raw": raw_join[:115], "clean": out[:115]})
    return lines, sup_c, sub_c, samples, " ".join(header_texts)

def extract_book(subj_id, title, pdf_path, max_units):
    doc = pymupdf.open(pdf_path)
    n_pages = len(doc)
    raw_lines_tot = raw_frag = clean_lines_tot = clean_frag = 0
    sup_tot = sub_tot = ex_blocks = 0
    repair_samples = []

    raw_chunks, clean_chunks, questions = [], [], []
    cur_unit, cur_snum, cur_sec, cur_sec_title = 1, 1, "1.1", ""
    in_ex = False
    is_unit_rev = False
    ex_prose_run = 0
    ex_pages = 0
    pending_qnum = False
    cur_q = None

    def flush_q():
        nonlocal cur_q
        if not cur_q:
            return
        qt = re.sub(r"\s+", " ", cur_q["text"]).strip()
        words = re.findall(r"[A-Za-z]{3,}", qt)
        if 30 <= len(qt) <= 340 and len(words) >= 5 and not qt.lower().startswith(("figure ", "table ", "fig.", "answer the following")):
            cur_q["text"] = qt
            questions.append(cur_q)
        cur_q = None

    for pno in range(n_pages):
        page = doc[pno]
        raw_txt = page.get_text("text")
        if is_toc_page(pno, raw_txt):
            continue

        r_lines = [ln.strip() for ln in raw_txt.splitlines() if ln.strip()]
        raw_lines_tot += len(r_lines)
        raw_frag += sum(1 for ln in r_lines if len(ln) <= 3)

        c_lines_meta, sup_c, sub_c, samp, hdr_txt = cluster_page_lines(page)
        sup_tot += sup_c; sub_tot += sub_c
        for s in samp:
            if len(repair_samples) < 5:
                s["page"] = pno + 1
                repair_samples.append(s)

        # Update unit monotonically from running page header before body parsing
        mh = PAT_UNIT.search(hdr_txt)
        if mh:
            u_h = int(mh.group(1))
            if 1 <= u_h <= max_units and u_h == cur_unit + 1:
                flush_q()
                in_ex = False; is_unit_rev = False; ex_pages = 0; ex_prose_run = 0; pending_qnum = False
                cur_unit = u_h; cur_snum = 1; cur_sec = f"{cur_unit}.1"
                cur_sec_title = mh.group(2).strip()[:60]

        c_lines = [x[0] for x in c_lines_meta]
        clean_lines_tot += len(c_lines)
        clean_frag += sum(1 for ln in c_lines if len(ln) <= 3)

        if in_ex:
            ex_pages += 1
            if ex_pages > 4:
                flush_q()
                in_ex = False; is_unit_rev = False; ex_pages = 0; pending_qnum = False

        lesson_clean = []
        page_had_ex = False
        for idx_l, (ln, sz) in enumerate(c_lines_meta):
            if PAT_TOC_NOISE.search(ln):
                continue
            mu = PAT_UNIT.match(ln) if len(ln) < 95 else None
            if mu:
                u_cand = int(mu.group(1))
                if 1 <= u_cand <= max_units and u_cand == cur_unit + 1:
                    flush_q()
                    in_ex = False; is_unit_rev = False; ex_pages = 0; ex_prose_run = 0; pending_qnum = False
                    cur_unit = u_cand; cur_snum = 1; cur_sec = f"{cur_unit}.1"
                    cur_sec_title = mu.group(2).strip()[:60]
                    continue

            ms = PAT_SEC_TEXT.match(ln) if len(ln) < 95 else None
            if ms and "group work" not in ln.lower() and "activity" not in ln.lower():
                u_s, s_num, s_ttl = int(ms.group(1)), int(ms.group(2)), ms.group(3).strip()
                if 1 <= u_s <= max_units and 1 <= s_num <= 20 and u_s in (cur_unit, cur_unit + 1):
                    flush_q()
                    in_ex = False; is_unit_rev = False; ex_pages = 0; ex_prose_run = 0; pending_qnum = False
                    if u_s != cur_unit:
                        cur_unit = u_s; cur_snum = s_num
                    elif s_num >= cur_snum:
                        cur_snum = s_num
                    cur_sec = f"{cur_unit}.{cur_snum}"
                    cur_sec_title = s_ttl[:65]
                    lesson_clean.append(ln)
                    continue

            mso = PAT_SEC_SOLO.match(ln)
            if mso and not in_ex:
                u_s, s_num = int(mso.group(1)), int(mso.group(2))
                if u_s == cur_unit and cur_snum <= s_num <= cur_snum + 2 and s_num <= 20:
                    cur_snum = s_num
                    cur_sec = f"{cur_unit}.{cur_snum}"
                    if idx_l + 1 < len(c_lines_meta) and len(c_lines_meta[idx_l + 1][0]) < 85:
                        cur_sec_title = c_lines_meta[idx_l + 1][0][:65]
                    continue

            if PAT_EX_START.match(ln) and len(ln) < 90:
                flush_q()
                if not in_ex:
                    ex_blocks += 1
                in_ex = True
                is_unit_rev = bool(PAT_UNIT_REV.search(ln))
                ex_pages = 0; ex_prose_run = 0; pending_qnum = False; page_had_ex = True
                continue
            if in_ex and PAT_EX_EXIT.match(ln):
                flush_q()
                in_ex = False; is_unit_rev = False; ex_pages = 0; ex_prose_run = 0; pending_qnum = False
                lesson_clean.append(ln)
                continue

            if in_ex:
                page_had_ex = True
                mq = PAT_QNUM.match(ln)
                mqs = PAT_QNUM_SOLO.match(ln)
                mqb = PAT_QBULLET.match(ln)
                if mq:
                    flush_q()
                    pending_qnum = False; ex_prose_run = 0
                    cur_q = {"subject": subj_id, "unit": cur_unit, "section": cur_sec, "page": pno + 1, "is_unit_rev": is_unit_rev, "text": mq.group(2)}
                elif mqs:
                    flush_q()
                    pending_qnum = True; ex_prose_run = 0
                elif pending_qnum:
                    pending_qnum = False; ex_prose_run = 0
                    cur_q = {"subject": subj_id, "unit": cur_unit, "section": cur_sec, "page": pno + 1, "is_unit_rev": is_unit_rev, "text": ln}
                elif mqb:
                    flush_q()
                    ex_prose_run = 0
                    cur_q = {"subject": subj_id, "unit": cur_unit, "section": cur_sec, "page": pno + 1, "is_unit_rev": is_unit_rev, "text": mqb.group(1)}
                elif PAT_SUBITEM.match(ln):
                    ex_prose_run = 0
                    if cur_q is not None and len(cur_q["text"]) < 310:
                        cur_q["text"] += " " + ln
                else:
                    if len(ln) > 135:
                        ex_prose_run += 1
                    else:
                        ex_prose_run = 0
                    if ex_prose_run >= 2:
                        flush_q()
                        in_ex = False; is_unit_rev = False; ex_pages = 0; ex_prose_run = 0; pending_qnum = False
                        lesson_clean.append(ln)
                    elif cur_q is not None and len(cur_q["text"]) < 310:
                        cur_q["text"] += " " + ln
            else:
                lesson_clean.append(ln)

        flush_q()

        lesson_raw = []
        raw_in_ex = False
        for ln in r_lines:
            if PAT_EX_START.match(ln) and len(ln) < 90:
                raw_in_ex = True
                continue
            if raw_in_ex and (PAT_EX_EXIT.match(ln) or PAT_SEC_TEXT.match(ln) or PAT_UNIT.match(ln)):
                raw_in_ex = False
            if not raw_in_ex:
                lesson_raw.append(ln)

        if len(" ".join(lesson_clean)) > 120:
            body_c = "\n".join(lesson_clean)
            anchor = f"{cur_sec_title}. {cur_sec_title}. " if cur_sec_title else ""
            for start in range(0, len(body_c), 680):
                seg = body_c[start:start + 850].strip()
                if len(seg) >= 120:
                    clean_chunks.append({"subject": subj_id, "unit": cur_unit, "section": cur_sec, "page": pno + 1, "text": anchor + seg})
        if len(" ".join(lesson_raw)) > 120 and not (page_had_ex and len(lesson_clean) < 4):
            body_r = "\n".join(lesson_raw)
            for start in range(0, len(body_r), 680):
                seg = body_r[start:start + 850].strip()
                if len(seg) >= 120:
                    raw_chunks.append({"subject": subj_id, "unit": cur_unit, "section": cur_sec, "page": pno + 1, "text": seg})

    doc.close()

    valid_units = set(c["unit"] for c in clean_chunks)
    valid_secs = set(c["section"] for c in clean_chunks)
    seen_txt, dedup_q = set(), []
    for q in questions:
        if q["unit"] not in valid_units:
            continue
        k = re.sub(r"\W+", "", q["text"].lower())[:45]
        if k not in seen_txt:
            seen_txt.add(k)
            q["has_sec"] = (not q["is_unit_rev"]) and (q["section"] in valid_secs)
            dedup_q.append(q)

    if len(dedup_q) > 80:
        idx = np.linspace(0, len(dedup_q) - 1, 80, dtype=int)
        dedup_q = [dedup_q[i] for i in idx]

    q_sigs = [re.sub(r"\s+", " ", q["text"].lower())[:40] for q in dedup_q]
    def strip_leaks(ch_list):
        kept, dropped = [], 0
        for c in ch_list:
            norm_c = re.sub(r"\s+", " ", c["text"].lower())
            if any(sig in norm_c for sig in q_sigs):
                dropped += 1
            else:
                kept.append(c)
        return kept, dropped

    clean_chunks, leak_c = strip_leaks(clean_chunks)
    raw_chunks, leak_r = strip_leaks(raw_chunks)

    stats = {
        "subject": subj_id, "title": title, "pages": n_pages,
        "units_found": len(valid_units), "sections_found": len(valid_secs),
        "raw_chunks": len(raw_chunks), "clean_chunks": len(clean_chunks),
        "leaks_purged_raw": leak_r, "leaks_purged_clean": leak_c,
        "sup_repaired": sup_tot, "sub_repaired": sub_tot,
        "total_script_repaired": sup_tot + sub_tot,
        "raw_frag_pct": round(100.0 * raw_frag / max(1, raw_lines_tot), 2),
        "clean_frag_pct": round(100.0 * clean_frag / max(1, clean_lines_tot), 2),
        "exercise_blocks_stripped": ex_blocks,
        "eval_questions_unit": len(dedup_q),
        "eval_questions_section": sum(1 for q in dedup_q if q["has_sec"]),
        "repair_samples": repair_samples,
    }
    return stats, raw_chunks, clean_chunks, dedup_q
STOP = set("the a an of to in for on with at by from is are was were be been being as that this these those which what who how why when where can could should would may might will do does did have has had it its their there they we you our your and or but if then than so not no into onto over under about between through during before after".split())

def tok_std(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP and len(t) > 1]

def tok_eq(text):
    t = re.sub(r"([A-Za-z0-9]+)\s*([+-])(?=\s|$|[,\.;\)])", r"\1\2", text)
    raw = re.findall(r"[a-z0-9\u2070-\u207f\u2080-\u2099\u00b2\u00b3\u00b9]+[+-]?", t.lower())
    out = []
    for w in raw:
        if w in STOP or len(w) <= 1:
            continue
        out.append(w)
        base = re.sub(r"[\u2070-\u207f\u2080-\u2099\u00b2\u00b3\u00b9+-]+$", "", w)
        if base and base != w and len(base) > 1:
            out.append(base)
    return out

def feats_subword(text):
    toks = tok_eq(text)
    out = list(toks)
    for w in toks:
        if len(w) >= 5 and w.isalpha():
            for i in range(len(w) - 3):
                out.append("#" + w[i:i+4])
    return out

class EdgeRetriever:
    def __init__(self, chunks, group_key="unit", k_lsa=32, max_vocab=4500):
        self.chunks = chunks
        self.group_key = group_key
        self.N = len(chunks)
        t0 = time.perf_counter()
        self.bm25 = BM25Okapi([tok_eq(c["text"]) for c in chunks])

        docs_f = [feats_subword(c["text"]) for c in chunks]
        df = {}
        for fs in docs_f:
            for f in set(fs):
                df[f] = df.get(f, 0) + 1
        vocab_items = sorted(((cnt, f) for f, cnt in df.items() if cnt >= 2), reverse=True)[:max_vocab]
        self.vocab = {f: i for i, (_, f) in enumerate(vocab_items)}
        V = len(self.vocab)
        self.idf = np.zeros(V, dtype=np.float32)
        for f, idx in self.vocab.items():
            self.idf[idx] = math.log((self.N + 1.0) / (df[f] + 1.0)) + 1.0

        X = np.zeros((self.N, V), dtype=np.float32)
        for i, fs in enumerate(docs_f):
            counts = {}
            for f in fs:
                j = self.vocab.get(f)
                if j is not None:
                    counts[j] = counts.get(j, 0) + 1
            for j, c in counts.items():
                X[i, j] = (1.0 + math.log(c)) * self.idf[j]
        self.X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)

        rng = np.random.default_rng(42)
        k_eff = min(k_lsa, max(2, min(self.N - 1, V - 1)))
        omega = rng.standard_normal((V, min(V, k_eff + 8))).astype(np.float32)
        Q, _ = np.linalg.qr(self.X @ omega)
        U_b, S_b, Vt = np.linalg.svd(Q.T @ self.X, full_matrices=False)
        self.Vt_k = Vt[:k_eff]
        Z = (Q @ U_b[:, :k_eff]) * S_b[:k_eff]
        self.Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8)

        self.groups = sorted(set(c[group_key] for c in chunks))
        self.g_idx = {g: i for i, g in enumerate(self.groups)}
        self.doc_g = np.array([self.g_idx[c[group_key]] for c in chunks], dtype=np.int32)
        C = np.zeros((len(self.groups), V), dtype=np.float32)
        for g, gi in self.g_idx.items():
            vec = self.X[self.doc_g == gi].mean(axis=0)
            C[gi] = vec / (np.linalg.norm(vec) + 1e-8)
        self.C = C
        self.build_s = round(time.perf_counter() - t0, 3)

    def _qvec(self, q):
        v = np.zeros(len(self.vocab), dtype=np.float32)
        counts = {}
        for f in feats_subword(q):
            j = self.vocab.get(f)
            if j is not None:
                counts[j] = counts.get(j, 0) + 1
        for j, c in counts.items():
            v[j] = (1.0 + math.log(c)) * self.idf[j]
        return v / (float(np.linalg.norm(v)) + 1e-8)

    def route_probs(self, qv, mode="fixed", T=0.08):
        sims = self.C @ qv
        G = len(sims)
        if G <= 1:
            return np.ones(1, dtype=np.float32), 1.0, 0.0
        if mode == "adaptive":
            z0 = (sims - sims.max()) / 0.08
            p0 = np.exp(z0); p0 /= p0.sum()
            H = float(-np.sum(p0 * np.log(p0 + 1e-12)) / math.log(G))
            T_eff = 0.08 + 0.42 * H
            lam_scale = (1.0 - H) ** 2
            z = (sims - sims.max()) / T_eff
            p = np.exp(z); p /= p.sum()
            return p, lam_scale, H
        z = (sims - sims.max()) / T
        p = np.exp(z); p /= p.sum()
        return p, 1.0, 0.0

    def rank(self, q, mode="adaptive", T=0.08, lam=1.5, use_routing=True):
        s_bm = np.asarray(self.bm25.get_scores(tok_eq(q)), dtype=np.float32)
        qv = self._qvec(q)
        s_tf = self.X @ qv
        qz = self.Vt_k @ qv
        qz = qz / (np.linalg.norm(qz) + 1e-8)
        s_ls = self.Z @ qz

        r_bm = np.empty(self.N, dtype=np.float32); r_bm[np.argsort(-s_bm)] = np.arange(1, self.N + 1)
        r_tf = np.empty(self.N, dtype=np.float32); r_tf[np.argsort(-s_tf)] = np.arange(1, self.N + 1)
        r_ls = np.empty(self.N, dtype=np.float32); r_ls[np.argsort(-s_ls)] = np.arange(1, self.N + 1)
        rrf = 1.5 / (20.0 + r_bm) + 1.2 / (20.0 + r_tf) + 0.5 / (20.0 + r_ls)

        if use_routing:
            probs, lam_s, _ = self.route_probs(qv, mode=mode, T=T)
            scores = rrf * (1.0 + (lam * lam_s) * probs[self.doc_g])
            top_g = self.groups[int(np.argmax(probs))]
        else:
            scores = rrf
            top_g = self.groups[int(np.argmax(self.C @ qv))]
        return np.argsort(-scores), top_g, float(s_bm.max()) if self.N else 0.0

def eval_rankings(chunks, questions, rank_fn, target_key="unit"):
    r1 = r3 = r5 = mrr = 0.0
    lats = []
    valid = [q for q in questions if target_key != "section" or q.get("has_sec", True)]
    if not valid:
        return {"n": 0, "r1": 0.0, "r3": 0.0, "r5": 0.0, "mrr": 0.0, "p50_ms": 0.0, "p95_ms": 0.0}
    for q in valid:
        t0 = time.perf_counter()
        order = rank_fn(q["text"])
        lats.append((time.perf_counter() - t0) * 1000.0)
        tgt = q[target_key]
        hit = None
        for rk, idx in enumerate(order[:25], 1):
            if chunks[idx][target_key] == tgt:
                hit = rk
                break
        if hit is not None:
            if hit <= 1: r1 += 1
            if hit <= 3: r3 += 1
            if hit <= 5: r5 += 1
            mrr += 1.0 / hit
    n = len(valid)
    return {
        "n": n, "r1": round(100 * r1 / n, 1), "r3": round(100 * r3 / n, 1),
        "r5": round(100 * r5 / n, 1), "mrr": round(mrr / n, 3),
        "p50_ms": round(float(np.median(lats)), 2),
        "p95_ms": round(float(np.percentile(lats, 95)), 2),
    }

proc = psutil.Process(os.getpid())
out = {"per_subject": [], "temp_sweep": {}, "unified_4book": {}}
all_raw, all_clean, all_q = [], [], []

for sid, title, path, max_u in BOOKS:
    stats, r_ch, c_ch, qs = extract_book(sid, title, path, max_u)
    all_raw.extend(r_ch); all_clean.extend(c_ch); all_q.extend(qs)

    bm_raw = BM25Okapi([tok_std(c["text"]) for c in r_ch])
    bm_eq = BM25Okapi([tok_eq(c["text"]) for c in c_ch])
    ret = EdgeRetriever(c_ch, group_key="unit", k_lsa=32, max_vocab=4500)
    ram_mb = round(proc.memory_info().rss / (1024 * 1024), 1)

    res_u = {
        "raw_bm25": eval_rankings(r_ch, qs, lambda qt: np.argsort(-np.asarray(bm_raw.get_scores(tok_std(qt)))), "unit"),
        "eq_bm25": eval_rankings(c_ch, qs, lambda qt: np.argsort(-np.asarray(bm_eq.get_scores(tok_eq(qt)))), "unit"),
        "hybrid_rrf": eval_rankings(c_ch, qs, lambda qt: ret.rank(qt, use_routing=False)[0], "unit"),
        "unit_rrf_T008": eval_rankings(c_ch, qs, lambda qt: ret.rank(qt, mode="fixed", T=0.08)[0], "unit"),
        "unit_rrf_adapt": eval_rankings(c_ch, qs, lambda qt: ret.rank(qt, mode="adaptive")[0], "unit"),
    }
    res_s = {
        "raw_bm25": eval_rankings(r_ch, qs, lambda qt: np.argsort(-np.asarray(bm_raw.get_scores(tok_std(qt)))), "section"),
        "eq_bm25": eval_rankings(c_ch, qs, lambda qt: np.argsort(-np.asarray(bm_eq.get_scores(tok_eq(qt)))), "section"),
        "hybrid_rrf": eval_rankings(c_ch, qs, lambda qt: ret.rank(qt, use_routing=False)[0], "section"),
        "unit_rrf_T008": eval_rankings(c_ch, qs, lambda qt: ret.rank(qt, mode="fixed", T=0.08)[0], "section"),
        "unit_rrf_adapt": eval_rankings(c_ch, qs, lambda qt: ret.rank(qt, mode="adaptive")[0], "section"),
    }
    sweep = {}
    for T in (0.08, 0.15, 0.25, 0.50, 1.0):
        sweep[str(T)] = eval_rankings(c_ch, qs, lambda qt, tv=T: ret.rank(qt, mode="fixed", T=tv)[0], "section")
    sweep["adaptive"] = res_s["unit_rrf_adapt"]
    out["temp_sweep"][sid] = sweep

    stats["build_s"] = ret.build_s
    stats["rss_mb"] = ram_mb
    stats["unit_eval"] = res_u
    stats["section_eval"] = res_s
    out["per_subject"].append(stats)
    print(f"[{sid:11s}] u={stats['units_found']} sec={stats['sections_found']} ch={stats['clean_chunks']} qU={stats['eval_questions_unit']} qS={stats['eval_questions_section']} "
          f"rep={stats['total_script_repaired']} frag={stats['raw_frag_pct']}%->{stats['clean_frag_pct']}% | "
          f"U-MRR: {res_u['raw_bm25']['mrr']:.3f}->{res_u['unit_rrf_adapt']['mrr']:.3f} | "
          f"S-MRR: {res_s['raw_bm25']['mrr']:.3f}->T08:{res_s['unit_rrf_T008']['mrr']:.3f}->Adp:{res_s['unit_rrf_adapt']['mrr']:.3f}")

for c in all_clean:
    c["sub_unit"] = f"{c['subject']}_u{c['unit']}"
    c["sub_sec"] = f"{c['subject']}_{c['section']}"
for c in all_raw:
    c["sub_unit"] = f"{c['subject']}_u{c['unit']}"
    c["sub_sec"] = f"{c['subject']}_{c['section']}"
for q in all_q:
    q["sub_unit"] = f"{q['subject']}_u{q['unit']}"
    q["sub_sec"] = f"{q['subject']}_{q['section']}"

u_ret = EdgeRetriever(all_clean, group_key="subject", k_lsa=48, max_vocab=6500)
su_ret = EdgeRetriever(all_clean, group_key="sub_unit", k_lsa=48, max_vocab=6500)
bm_all_raw = BM25Okapi([tok_std(c["text"]) for c in all_raw])

subj_names = [b[0] for b in BOOKS]
conf = {s: {t: 0 for t in subj_names} for s in subj_names}
subj_hits = 0
for q in all_q:
    _, pred_s, _ = u_ret.rank(q["text"], mode="adaptive")
    conf[q["subject"]][pred_s] += 1
    if pred_s == q["subject"]:
        subj_hits += 1

sec_q = [q for q in all_q if q.get("has_sec")]
out["unified_4book"] = {
    "total_pages": sum(s["pages"] for s in out["per_subject"]),
    "total_chunks": len(all_clean),
    "total_questions": len(all_q),
    "total_section_questions": len(sec_q),
    "build_s": su_ret.build_s,
    "rss_mb": round(proc.memory_info().rss / (1024 * 1024), 1),
    "subject_routing_acc_pct": round(100.0 * subj_hits / max(1, len(all_q)), 1),
    "confusion_matrix": conf,
    "raw_bm25_subject": eval_rankings(all_raw, all_q, lambda qt: np.argsort(-np.asarray(bm_all_raw.get_scores(tok_std(qt)))), "subject"),
    "edge_adapt_subject": eval_rankings(all_clean, all_q, lambda qt: su_ret.rank(qt, mode="adaptive")[0], "subject"),
    "raw_bm25_unit": eval_rankings(all_raw, all_q, lambda qt: np.argsort(-np.asarray(bm_all_raw.get_scores(tok_std(qt)))), "sub_unit"),
    "edge_adapt_unit": eval_rankings(all_clean, all_q, lambda qt: su_ret.rank(qt, mode="adaptive")[0], "sub_unit"),
    "raw_bm25_section": eval_rankings(all_raw, sec_q, lambda qt: np.argsort(-np.asarray(bm_all_raw.get_scores(tok_std(qt)))), "sub_sec"),
    "edge_adapt_section": eval_rankings(all_clean, sec_q, lambda qt: su_ret.rank(qt, mode="adaptive")[0], "sub_sec"),
}

os.makedirs("results", exist_ok=True)
with open("results/natsci_4book_benchmark.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)

u = out["unified_4book"]
print(f"=== UNIFIED 4-BOOK ({u['total_pages']} pp, {u['total_chunks']} chunks, nU={u['total_questions']}, nS={u['total_section_questions']}, RSS={u['rss_mb']} MB) ===")
print(f"Subject Centroid Acc: {u['subject_routing_acc_pct']}% | "
      f"Subj R@1: {u['raw_bm25_subject']['r1']}%->{u['edge_adapt_subject']['r1']}% | "
      f"Unit MRR: {u['raw_bm25_unit']['mrr']}->{u['edge_adapt_unit']['mrr']} | "
      f"Sec MRR: {u['raw_bm25_section']['mrr']}->{u['edge_adapt_section']['mrr']} | "
      f"p50={u['edge_adapt_section']['p50_ms']}ms")
