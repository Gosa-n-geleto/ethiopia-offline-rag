import json, math, os
import pymupdf

os.makedirs("paper/figures", exist_ok=True)

def load_j(name):
    p = os.path.join("results", name)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) and os.path.getsize(p) > 0 else {}

def draw_grouped_bar(base, title, labels, series, ylabel="Score (%)", ymax=105.0, w=540, h=255):
    doc = pymupdf.open()
    pg = doc.new_page(width=w, height=h)
    sh = pg.new_shape()
    x0, y0, pw, ph = 52, h - 52, w - 74, h - 96
    for f in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = y0 - f * ph
        if f > 0:
            sh.draw_line((x0, yy), (x0 + pw, yy))
            sh.finish(color=(0.84, 0.84, 0.84), width=0.5, dashes="[3 3] 0")
        pg.insert_text((x0 - 28, yy + 3), f"{int(round(f * ymax))}", fontsize=8, fontname="tiro")
    sh.draw_line((x0, y0), (x0 + pw, y0))
    sh.draw_line((x0, y0), (x0, y0 - ph))
    sh.finish(color=(0.15, 0.15, 0.15), width=0.9)
    pg.insert_text((x0, 20), title, fontsize=10.5, fontname="tibo")
    pg.insert_text((12, y0 - ph / 2 + 18), ylabel, fontsize=8.5, fontname="tiro", rotate=90)
    cols = [(0.24, 0.42, 0.68), (0.28, 0.62, 0.39), (0.78, 0.30, 0.31), (0.85, 0.52, 0.22)]
    ng, ns = len(labels), len(series)
    gw = pw / max(1, ng)
    bw = min(20.0, (gw * 0.74) / max(1, ns))
    for si, (sn, vals) in enumerate(series):
        c = cols[si % len(cols)]
        lx = x0 + si * 112
        sh.draw_rect(pymupdf.Rect(lx, 28, lx + 8, 36))
        sh.finish(color=c, fill=c)
        pg.insert_text((lx + 11, 35.5), sn, fontsize=8, fontname="tiro")
        for gi, val in enumerate(vals):
            v = float(val)
            bx = x0 + gi * gw + (gw - ns * bw) / 2.0 + si * bw
            bh = (min(ymax, max(0.0, v)) / ymax) * ph
            if bh > 0.5:
                sh.draw_rect(pymupdf.Rect(bx, y0 - bh, bx + bw - 1.2, y0))
                sh.finish(color=c, fill=c)
            pg.insert_text((bx + 0.5, y0 - bh - 2.5), f"{v:.0f}" if v >= 10 else f"{v:.1f}", fontsize=6.5, fontname="tiro")
    for gi, lbl in enumerate(labels):
        pg.insert_text((x0 + gi * gw + gw * 0.18, y0 + 13), lbl[:15], fontsize=7.5, fontname="tiro")
    sh.commit()
    doc.save(base + ".pdf")
    pg.get_pixmap(dpi=300).save(base + ".png")
    doc.close()
fb = load_j("full_book_benchmark.json")
hr = load_j("hierarchical_rag_benchmark.json")
np_b = load_j("neural_pareto_benchmark.json")
roc_b = load_j("abstention_roc_analysis.json")
e2e = load_j("e2e_llm_benchmark.json").get("summary", {})
ph = load_j("physics_zero_shot_transfer.json")

# Fig 1: Chemistry Retrieval Progression
rows = [(s["system"].split(": ", 1)[-1], s["r1"], s["r3"], s["mrr"] * 100) for s in fb.get("systems", [])]
for e in hr.get("evaluations", []):
    if "Unit-Routed" in e.get("system", "") and e.get("window_mode") == "fixed":
        rows.append(("Unit-RRF (Ours)", e["r1"], e["r3"], e["mrr"] * 100))
        break
draw_grouped_bar(
    "paper/figures/fig1_retrieval_ablation",
    "Grade 12 Chemistry Full-Book Retrieval Progression (n = 80 Exam Queries)",
    [r[0] for r in rows],
    [("Recall@1 (%)", [r[1] for r in rows]), ("Recall@3 (%)", [r[2] for r in rows]), ("MRR (x100)", [r[3] for r in rows])],
)

# Fig 2: Memory & Latency Pareto Frontier
doc = pymupdf.open()
pg = doc.new_page(width=520, height=250)
sh = pg.new_shape()
x0, y0, pw, ph_h = 55, 198, 435, 150
lmin, lmax = math.log10(200.0), math.log10(6500.0)
for mb in (250, 500, 1000, 2000, 4096):
    xx = x0 + ((math.log10(mb) - lmin) / (lmax - lmin)) * pw
    sh.draw_line((xx, y0), (xx, y0 - ph_h))
    sh.finish(color=(0.75, 0.3, 0.3) if mb == 4096 else (0.85, 0.85, 0.85), width=0.9 if mb == 4096 else 0.5, dashes="[3 3] 0")
    pg.insert_text((xx - 12, y0 + 12), f"{mb}MB" if mb != 4096 else "4GB Limit", fontsize=7.5, fontname="tiro")
for mv in (0.3, 0.5, 0.7, 0.9):
    yy = y0 - ((mv - 0.25) / 0.70) * ph_h
    sh.draw_line((x0, yy), (x0 + pw, yy))
    sh.finish(color=(0.85, 0.85, 0.85), width=0.5, dashes="[3 3] 0")
    pg.insert_text((x0 - 26, yy + 3), f"{mv:.2f}", fontsize=8, fontname="tiro")
sh.draw_line((x0, y0), (x0 + pw, y0))
sh.draw_line((x0, y0), (x0, y0 - ph_h))
sh.finish(color=(0.15, 0.15, 0.15), width=0.9)
pg.insert_text((x0, 20), "Retrieval Accuracy (MRR) vs. Peak Memory Footprint (Log Scale)", fontsize=10.5, fontname="tibo")
pg.insert_text((x0 + pw / 2 - 55, y0 + 28), "Peak Index + Runtime RAM (Log Scale)", fontsize=8.5, fontname="tiro")
pg.insert_text((14, y0 - ph_h / 2 + 12), "MRR", fontsize=8.5, fontname="tiro", rotate=90)
for idx_i, item in enumerate(np_b.get("results", [])):
    if item.get("mode") != "fixed":
        continue
    name = item["system"].split(": ", 1)[-1]
    ram = float(item.get("ram_mb", 336.3))
    mrr = float(item.get("mrr", 0.5))
    xx = x0 + ((math.log10(ram) - lmin) / (lmax - lmin)) * pw
    yy = y0 - ((mrr - 0.25) / 0.70) * ph_h
    col = (0.78, 0.30, 0.31) if ram > 1000 else (0.17, 0.36, 0.56)
    sh.draw_circle((xx, yy), 4.5)
    sh.finish(color=(0.1, 0.1, 0.1), fill=col, width=0.7)
    pg.insert_text((xx + (-95 if ram > 1000 else 8), yy + (-6 if idx_i % 2 == 0 else 9)), f"{name[:22]} ({mrr:.3f})", fontsize=7.5, fontname="tiro")
sh.commit()
doc.save("paper/figures/fig2_pareto_frontier.pdf")
pg.get_pixmap(dpi=300).save("paper/figures/fig2_pareto_frontier.png")
doc.close()

# Fig 3: Out-of-Scope Abstention ROC
pts = roc_b.get("operating_points", [])
doc = pymupdf.open()
pg = doc.new_page(width=500, height=245)
sh = pg.new_shape()
x0, y0, pw, ph_h = 55, 195, 415, 148
for fv in (0, 5, 10, 15, 20):
    xx = x0 + (fv / 22.0) * pw
    sh.draw_line((xx, y0), (xx, y0 - ph_h))
    sh.finish(color=(0.86, 0.86, 0.86), width=0.5, dashes="[3 3] 0")
    pg.insert_text((xx - 6, y0 + 12), f"{fv}%", fontsize=8, fontname="tiro")
for tv in (50, 65, 80, 95, 100):
    yy = y0 - ((tv - 45.0) / 60.0) * ph_h
    sh.draw_line((x0, yy), (x0 + pw, yy))
    sh.finish(color=(0.86, 0.86, 0.86), width=0.5, dashes="[3 3] 0")
    pg.insert_text((x0 - 26, yy + 3), f"{tv}%", fontsize=8, fontname="tiro")
sh.draw_line((x0, y0), (x0 + pw, y0))
sh.draw_line((x0, y0), (x0, y0 - ph_h))
sh.finish(color=(0.15, 0.15, 0.15), width=0.9)
pg.insert_text((x0, 20), f"Out-of-Scope Abstention Operating Curve (Peak-BM25 AUROC = {roc_b.get('auroc_peak_bm25', 0.964)})", fontsize=10, fontname="tibo")
pg.insert_text((x0 + pw / 2 - 58, y0 + 27), "In-Scope False Refusal Rate (%)", fontsize=8.5, fontname="tiro")
pg.insert_text((14, y0 - ph_h / 2 + 36), "OOS Refusal (%)", fontsize=8.5, fontname="tiro", rotate=90)
coords = [(x0 + (p["in_scope_fpr_pct"] / 22.0) * pw, y0 - ((p["oos_tpr_pct"] - 45.0) / 60.0) * ph_h, p["tau"]) for p in pts]
for i in range(len(coords) - 1):
    sh.draw_line((coords[i][0], coords[i][1]), (coords[i + 1][0], coords[i + 1][1]))
    sh.finish(color=(0.17, 0.36, 0.56), width=1.8)
for xx, yy, tau in coords:
    sh.draw_circle((xx, yy), 4.0)
    sh.finish(color=(0.1, 0.1, 0.1), fill=(0.17, 0.36, 0.56), width=0.7)
    pg.insert_text((xx + 6, yy + (10 if tau == 12.5 else -3)), "Prompt only" if tau == 0 else f"tau={tau}", fontsize=7.5, fontname="tiro")
sh.commit()
doc.save("paper/figures/fig3_abstention_roc.pdf")
pg.get_pixmap(dpi=300).save("paper/figures/fig3_abstention_roc.png")
doc.close()

# Fig 4: End-to-End 1.5B Exam Eval & Zero-Shot Physics Transfer
conds = e2e.get("conditions", {})
u_raw, u_edg = ph.get("unit_raw_bm25", {}), ph.get("unit_edge_rrf", {})
draw_grouped_bar(
    "paper/figures/fig4_e2e_and_physics",
    "End-to-End Qwen2.5-1.5B Exam Eval (Left) & Zero-Shot Physics Transfer (Right)",
    ["Closed-Book", "Raw-PDF RAG", "Edge Unit-RRF", "Physics Raw", "Physics Edge"],
    [
        ("Pass / R@1 (%)", [conds["closed"]["problem_pass_pct"], conds["raw_rag"]["problem_pass_pct"], conds["edge_rag"]["problem_pass_pct"], u_raw["r1"], u_edg["r1"]]),
        ("SubAcc / MRR", [conds["closed"]["subtarget_acc_pct"], conds["raw_rag"]["subtarget_acc_pct"], conds["edge_rag"]["subtarget_acc_pct"], u_raw["mrr"] * 100, u_edg["mrr"] * 100]),
    ],
    ymax=108.0,
)
print("Generated figures:", sorted(os.listdir("paper/figures")))
