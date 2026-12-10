import json, os
import numpy as np

os.makedirs("paper/figures", exist_ok=True)

# 1. Audit all non-empty JSON benchmark files
res = {}
for fn in sorted(os.listdir("results")):
    if not fn.endswith(".json"):
        continue
    fp = os.path.join("results", fn)
    if os.path.getsize(fp) == 0:
        continue
    with open(fp, encoding="utf-8") as f:
        res[fn[:-5]] = json.load(f)

print("=== VERIFIED METRICS ACROSS ALL BENCHMARKS ===")
for k, v in res.items():
    print(f"\n--- {k} ---")
    if isinstance(v, dict):
        for sk, sv in v.items():
            if sk in ("in_scope_records", "oos_records", "cases"):
                print(f"  {sk}: <{len(sv)} records>")
            else:
                print(f"  {sk}: {json.dumps(sv)}")
    else:
        print(f"  list len={len(v)}: {json.dumps(v)}")

# 2. Extract plotting series
fb = res.get("full_book_benchmark", {})
hr = res.get("hierarchical_rag_benchmark", {})
sys_rows = []
for s in fb.get("systems", []):
    sys_rows.append((s["system"].split(": ", 1)[-1], s.get("r1", 0), s.get("r3", 0), s.get("r5", 0), s.get("mrr", 0)))
for e in hr.get("evaluations", []):
    if "Unit-Routed" in e.get("system", "") and e.get("window_mode") == "fixed":
        sys_rows.append(("Hierarchical Unit-RRF (Ours)", e.get("r1", 0), e.get("r3", 0), e.get("r5", 0), e.get("mrr", 0)))
        break

np_b = res.get("neural_pareto_benchmark", {})
roc_b = res.get("abstention_roc_analysis", {})
ab_b = res.get("abstention_benchmark", {})
e2e = res.get("e2e_llm_benchmark", {}).get("summary", {})
ph = res.get("physics_zero_shot_transfer", {})

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "serif", "font.size": 9.5, "axes.titlesize": 10.5,
        "axes.labelsize": 9.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2, "axes.spines.top": False, "axes.spines.right": False,
    })

    if sys_rows:
        labels = [r[0] for r in sys_rows]
        x = np.arange(len(labels))
        w = 0.26
        fig, ax = plt.subplots(figsize=(7.6, 3.6))
        ax.bar(x - w, [r[1] for r in sys_rows], width=w, label="Recall@1 (%)", color="#4C72B0")
        ax.bar(x, [r[2] for r in sys_rows], width=w, label="Recall@3 (%)", color="#55A868")
        ax.bar(x + w, [r[4] * 100 for r in sys_rows], width=w, label="MRR (x100)", color="#C44E52")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=22, ha="right")
        ax.set_ylabel("Score (%)")
        ax.set_ylim(0, 105)
        ax.set_title("Grade 12 Chemistry Full-Book Retrieval Progression (n=80 Exam Queries)")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(frameon=False, loc="upper left")
        fig.tight_layout()
        fig.savefig("paper/figures/fig1_retrieval_ablation.pdf")
        fig.savefig("paper/figures/fig1_retrieval_ablation.png", dpi=300)
        plt.close(fig)

    if np_b:
        fig, ax = plt.subplots(figsize=(6.4, 3.5))
        edge_ram = np_b.get("edge_ram_mb", 336.3)
        neur_ram = np_b.get("neural_ram_mb", 4395.0)
        for item in np_b.get("results", []):
            if item.get("mode") != "fixed":
                continue
            name = item["system"]
            is_neur = any(k in name for k in ("Neural", "MiniLM", "BGE", "Dense"))
            ram = neur_ram if is_neur else edge_ram
            mrr = item.get("mrr", 0)
            lat = item.get("p50_ms", item.get("lat_ms", 5.0))
            ax.scatter(ram, mrr, s=max(55, lat * 6), color="#C44E52" if is_neur else "#2B5C8F",
                       marker="s" if is_neur else "o", alpha=0.88, edgecolors="black", linewidths=0.6)
            ax.annotate(name.split(": ", 1)[-1][:26], (ram, mrr), xytext=(6, 4), textcoords="offset points", fontsize=7.8)
        ax.axvline(4096, color="#666666", linestyle=":", linewidth=1.1, label="4 GB Low-Cost Hardware Ceiling")
        ax.set_xscale("log")
        ax.set_xlabel("Peak Index + Runtime RAM Footprint (MB, Log Scale)")
        ax.set_ylabel("Mean Reciprocal Rank (MRR)")
        ax.set_title("Accuracy vs. Memory Footprint on Offline CPU Hardware")
        ax.grid(True, which="both", linestyle="--", alpha=0.3)
        ax.legend(frameon=False, loc="lower left")
        fig.tight_layout()
        fig.savefig("paper/figures/fig2_pareto_frontier.pdf")
        fig.savefig("paper/figures/fig2_pareto_frontier.png", dpi=300)
        plt.close(fig)

    if roc_b:
        pts = roc_b.get("operating_points", [])
        fprs = [p["in_scope_fpr_pct"] for p in pts]
        tprs = [p["oos_tpr_pct"] for p in pts]
        taus = [p["tau"] for p in pts]
        fig, ax = plt.subplots(figsize=(5.8, 3.5))
        ax.plot(fprs, tprs, marker="o", linewidth=2.0, color="#2B5C8F",
                label=f"E2E Peak-BM25 Gate (AUROC={roc_b.get('auroc_peak_bm25', 0.964)})")
        for f_x, t_y, tau in zip(fprs, tprs, taus):
            lbl = "Prompt only" if tau == 0 else f"tau={tau}"
            ax.annotate(lbl, (f_x, t_y), xytext=(5, -8 if tau == 12.5 else 4), textcoords="offset points", fontsize=7.8)
        ax.axhline(ab_b.get("out_of_scope_abstained_pct", 96.2), color="#55A868", linestyle="--", linewidth=1.1,
                   label=f"Retrieval Hybrid Gate (AUROC={ab_b.get('auroc_unnormalized_hybrid', 0.993)}, n=201)")
        ax.set_xlim(-2, 25)
        ax.set_ylim(40, 105)
        ax.set_xlabel("In-Scope False Refusal Rate (%)")
        ax.set_ylabel("Out-of-Scope Hallucination Refusal (%)")
        ax.set_title("Out-of-Scope STEM Abstention Operating Curve")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(frameon=False, loc="lower right")
        fig.tight_layout()
        fig.savefig("paper/figures/fig3_abstention_roc.pdf")
        fig.savefig("paper/figures/fig3_abstention_roc.png", dpi=300)
        plt.close(fig)

    if e2e and ph:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.4))
        conds = e2e.get("conditions", {})
        c_keys = ["closed", "raw_rag", "edge_rag"]
        x1 = np.arange(3)
        ax1.bar(x1 - 0.17, [conds[k]["problem_pass_pct"] for k in c_keys], width=0.34, label="Problem Pass (%)", color="#4C72B0")
        ax1.bar(x1 + 0.17, [conds[k]["subtarget_acc_pct"] for k in c_keys], width=0.34, label="Sub-Target Acc (%)", color="#DD8452")
        ax1.set_xticks(x1)
        ax1.set_xticklabels(["Closed-Book", "Raw-PDF RAG", "Edge Unit-RRF"])
        ax1.set_ylim(0, 50)
        ax1.set_ylabel("Accuracy (%)")
        ax1.set_title("(a) Qwen2.5-1.5B Exam Eval (n=14)")
        ax1.grid(axis="y", linestyle="--", alpha=0.35)
        ax1.legend(frameon=False, loc="upper left")

        u_raw = ph.get("unit_raw_bm25", {})
        u_edg = ph.get("unit_edge_rrf", {})
        x2 = np.arange(4)
        ax2.bar(x2 - 0.17, [u_raw.get("r1", 0), u_raw.get("r3", 0), u_raw.get("r5", 0), u_raw.get("mrr", 0) * 100],
                width=0.34, label="Raw PDF + BM25", color="#8C8C8C")
        ax2.bar(x2 + 0.17, [u_edg.get("r1", 0), u_edg.get("r3", 0), u_edg.get("r5", 0), u_edg.get("mrr", 0) * 100],
                width=0.34, label="Edge Unit-RRF", color="#55A868")
        ax2.set_xticks(x2)
        ax2.set_xticklabels(["R@1 (%)", "R@3 (%)", "R@5 (%)", "MRR (x100)"])
        ax2.set_ylim(0, 112)
        ax2.set_ylabel("Score (%)")
        ax2.set_title("(b) Zero-Shot Physics Transfer (n=54)")
        ax2.grid(axis="y", linestyle="--", alpha=0.35)
        ax2.legend(frameon=False, loc="lower right")
        fig.tight_layout()
        fig.savefig("paper/figures/fig4_e2e_and_physics.pdf")
        fig.savefig("paper/figures/fig4_e2e_and_physics.png", dpi=300)
        plt.close(fig)
    print("\nRendered figures via Matplotlib.")
except ImportError:
    import pymupdf
    def save_bar_pdf(path_base, title, labels, series_list):
        doc = pymupdf.open()
        page = doc.new_page(width=540, height=260)
        shape = page.new_shape()
        x0, y0, w, h = 55, 210, 460, 155
        shape.draw_line((x0, y0), (x0 + w, y0))
        shape.draw_line((x0, y0), (x0, y0 - h))
        shape.finish(color=(0.2, 0.2, 0.2), width=0.8)
        page.insert_text((x0, 26), title, fontsize=11, fontname="helv")
        colors = [(0.30, 0.45, 0.69), (0.33, 0.66, 0.41), (0.77, 0.31, 0.32)]
        n_grp = len(labels)
        n_ser = len(series_list)
        grp_w = w / max(1, n_grp)
        bar_w = min(22, (grp_w * 0.72) / max(1, n_ser))
        for si, (sname, vals) in enumerate(series_list):
            col = colors[si % len(colors)]
            lx = x0 + si * 115
            shape.draw_rect(pymupdf.Rect(lx, 34, lx + 9, 43))
            shape.finish(color=col, fill=col)
            page.insert_text((lx + 13, 42), sname, fontsize=8, fontname="helv")
            for gi, val in enumerate(vals):
                bx = x0 + gi * grp_w + grp_w * 0.14 + si * bar_w
                bh = (min(100.0, float(val)) / 100.0) * h
                shape.draw_rect(pymupdf.Rect(bx, y0 - bh, bx + bar_w - 1.5, y0))
                shape.finish(color=col, fill=col)
        for gi, lbl in enumerate(labels):
            page.insert_text((x0 + gi * grp_w + 4, y0 + 13), lbl[:14], fontsize=7, fontname="helv")
        shape.commit()
        doc.save(path_base + ".pdf")
        page.get_pixmap(dpi=250).save(path_base + ".png")
        doc.close()

    if sys_rows:
        save_bar_pdf("paper/figures/fig1_retrieval_ablation", "Grade 12 Chemistry Full-Book Retrieval Progression (n=80)",
                     [r[0] for r in sys_rows], [("R@1 (%)", [r[1] for r in sys_rows]), ("R@3 (%)", [r[2] for r in sys_rows]), ("MRR x100", [r[4]*100 for r in sys_rows])])
    if np_b:
        fixed = [r for r in np_b.get("results", []) if r.get("mode") == "fixed"]
        save_bar_pdf("paper/figures/fig2_pareto_frontier", "Accuracy vs. Memory Footprint (Edge vs. Dense Neural RAG)",
                     [r["system"].split(": ", 1)[-1] for r in fixed], [("MRR x100", [r.get("mrr", 0)*100 for r in fixed]), ("R@3 (%)", [r.get("r3", 0) for r in fixed])])
    if roc_b:
        pts = roc_b.get("operating_points", [])
        save_bar_pdf("paper/figures/fig3_abstention_roc", "Out-of-Scope Abstention Operating Curve (AUROC=0.964)",
                     [f"tau={p['tau']}" for p in pts], [("OOS Refusal (%)", [p["oos_tpr_pct"] for p in pts]), ("In-Scope FPR (%)", [p["in_scope_fpr_pct"] for p in pts])])
    if e2e and ph:
        conds = e2e.get("conditions", {})
        u
@'
import json, math, os
import numpy as np
import pymupdf

os.makedirs("paper/figures", exist_ok=True)

# 1. Load & print all verified benchmark JSONs
res = {}
for fn in sorted(os.listdir("results")):
    if not fn.endswith(".json"):
        continue
    fp = os.path.join("results", fn)
    if os.path.getsize(fp) == 0:
        continue
    with open(fp, encoding="utf-8") as f:
        res[fn[:-5]] = json.load(f)

print("=== VERIFIED METRICS ACROSS ALL BENCHMARKS ===")
for k, v in res.items():
    print(f"\n--- {k} ---")
    if isinstance(v, dict):
        for sk, sv in v.items():
            if sk in ("in_scope_records", "oos_records", "cases"):
                print(f"  {sk}: <{len(sv)} records>")
            else:
                print(f"  {sk}: {json.dumps(sv)}")
    else:
        print(f"  list len={len(v)}: {json.dumps(v)}")

def make_grouped_bar(path_base, title, labels, series, ylabel="Score (%)", ymax=105.0, width=540, height=255):
    doc = pymupdf.open()
    page = doc.new_page(width=width, height=height)
    sh = page.new_shape()
    x0, y0, pw, ph = 52, height - 52, width - 74, height - 96

    # Horizontal gridlines & y-ticks
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = y0 - frac * ph
        if frac > 0:
            sh.draw_line((x0, yy), (x0 + pw, yy))
            sh.finish(color=(0.82, 0.82, 0.82), width=0.5, dashes="[3 3] 0")
        page.insert_text((x0 - 28, yy + 3), f"{int(round(frac * ymax))}", fontsize=8, fontname="tiro", color=(0.2, 0.2, 0.2))

    # Axes
    sh.draw_line((x0, y0), (x0 + pw, y0))
    sh.draw_line((x0, y0), (x0, y0 - ph))
    sh.finish(color=(0.15, 0.15, 0.15), width=0.9)

    page.insert_text((x0, 20), title, fontsize=10.5, fontname="tibo", color=(0.1, 0.1, 0.1))
    page.insert_text((12, y0 - ph / 2 + 18), ylabel, fontsize=8.5, fontname="tiro", rotate=90, color=(0.15, 0.15, 0.15))

    palette = [(0.24, 0.42, 0.68), (0.28, 0.62, 0.39), (0.78, 0.30, 0.31), (0.85, 0.52, 0.22)]
    n_g, n_s = len(labels), len(series)
    gw = pw / max(1, n_g)
    bw = min(20.0, (gw * 0.74) / max(1, n_s))

    for si, (sname, vals) in enumerate(series):
        col = palette[si % len(palette)]
        lx = x0 + si * 112
        sh.draw_rect(pymupdf.Rect(lx, 28, lx + 8, 36))
        sh.finish(color=col, fill=col)
        page.insert_text((lx + 11, 35.5), sname, fontsize=8, fontname="tiro", color=(0.15, 0.15, 0.15))

        for gi, val in enumerate(vals):
            v = float(val)
            bx = x0 + gi * gw + (gw - n_s * bw) / 2.0 + si * bw
            bh = (min(ymax, max(0.0, v)) / ymax) * ph
            if bh > 0.5:
                sh.draw_rect(pymupdf.Rect(bx, y0 - bh, bx + bw - 1.2, y0))
                sh.finish(color=col, fill=col)
            page.insert_text((bx + 0.5, y0 - bh - 2.5), f"{v:.0f}" if v >= 10 else f"{v:.1f}", fontsize=6.5, fontname="tiro", color=(0.15, 0.15, 0.15))

    for gi, lbl in enumerate(labels):
        cx = x0 + gi * gw + gw * 0.22
        page.insert_text((cx, y0 + 13), lbl[:16], fontsize=7.5, fontname="tiro", color=(0.15, 0.15, 0.15))

    sh.commit()
    doc.save(path_base + ".pdf")
    page.get_pixmap(dpi=300).save(path_base + ".png")
    doc.close()

# Figure 1: Full-Book Retrieval Progression (Chemistry n=80)
fb = res.get("full_book_benchmark", {})
hr = res.get("hierarchical_rag_benchmark", {})
sys_rows = []
for s in fb.get("systems", []):
    sys_rows.append((s["system"].split(": ", 1)[-1], s.get("r1", 0), s.get("r3", 0), s.get("mrr", 0) * 100))
for e in hr.get("evaluations", []):
    if "Unit-Routed" in e.get("system", "") and e.get("window_mode") == "fixed":
        sys_rows.append(("Unit-RRF (Ours)", e.get("r1", 0), e.get("r3", 0), e.get("mrr", 0) * 100))
        break

if sys_rows:
    make_grouped_bar(
        "paper/figures/fig1_retrieval_ablation",
        "Grade 12 Chemistry Full-Book Retrieval Progression (n = 80 Exam Queries)",
        [r[0] for r in sys_rows],
        [("Recall@1 (%)", [r[1] for r in sys_rows]), ("Recall@3 (%)", [r[2] for r in sys_rows]), ("MRR (x100)", [r[3] for r in sys_rows])],
        ymax=105.0,
    )

# Figure 2: Memory & Latency Pareto Frontier (Log-RAM Scatter)
np_b = res.get("neural_pareto_benchmark", {})
if np_b:
    doc = pymupdf.open()
    page = doc.new_page(width=520, height=250)
    sh = page.new_shape()
    x0, y0, pw, ph = 55, 198, 435, 150
    edge_ram = float(np_b.get("edge_ram_mb", 336.3))
    neur_ram = float(np_b.get("neural_ram_mb", 4395.0))
    lmin, lmax = math.log10(200.0), math.log10(6500.0)

    for mb in (250, 500, 1000, 2000, 4096):
        xx = x0 + ((math.log10(mb) - lmin) / (lmax - lmin)) * pw
        sh.draw_line((xx, y0), (xx, y0 - ph))
        sh.finish(color=(0.75, 0.3, 0.3) if mb == 4096 else (0.85, 0.85, 0.85), width=0.9 if mb == 4096 else 0.5, dashes="[3 3] 0")
        page.insert_text((xx - 12, y0 + 12), f"{mb}MB" if mb != 4096 else "4GB Limit", fontsize=7.5, fontname="tiro", color=(0.2, 0.2, 0.2))

    for mv in (0.3, 0.5, 0.7, 0.9):
        yy = y0 - ((mv - 0.25) / 0.70) * ph
        sh.draw_line((x0, yy), (x0 + pw, yy))
        sh.finish(color=(0.85, 0.85, 0.85), width=0.5, dashes="[3 3] 0")
        page.insert_text((x0 - 26, yy + 3), f"{mv:.2f}", fontsize=8, fontname="tiro")

    sh.draw_line((x0, y0), (x0 + pw, y0))
    sh.draw_line((x0, y0), (x0, y0 - ph))
    sh.finish(color=(0.15, 0.15, 0.15), width=0.9)
    page.insert_text((x0, 20), "Retrieval Accuracy (MRR) vs. Peak Memory Footprint (Log Scale)", fontsize=10.5, fontname="tibo")
    page.insert_text((x0 + pw / 2 - 55, y0 + 28), "Peak Index + Runtime RAM (Log Scale)", fontsize=8.5, fontname="tiro")
    page.insert_text((14, y0 - ph / 2 + 12), "MRR", fontsize=8.5, fontname="tiro", rotate=90)

    for idx_i, item in enumerate(np_b.get("results", [])):
        if item.get("mode") != "fixed":
            continue
        name = item["system"].split(": ", 1)[-1]
        is_n = any(k in name for k in ("Neural", "MiniLM", "BGE", "Dense"))
        ram = neur_ram if is_n else edge_ram
        mrr = float(item.get("mrr", 0.5))
        xx = x0 + ((math.log10(ram) - lmin) / (lmax - lmin)) * pw
        yy = y0 - ((mrr - 0.25) / 0.70) * ph
        col = (0.78, 0.30, 0.31) if is_n else (0.17, 0.36, 0.56)
        sh.draw_circle((xx, yy), 4.5)
        sh.finish(color=(0.1, 0.1, 0.1), fill=col, width=0.7)
        dy_off = -6 if (idx_i % 2 == 0) else 9
        dx_off = -85 if is_n else 8
        page.insert_text((xx + dx_off, yy + dy_off), f"{name[:22]} ({mrr:.3f})", fontsize=7.5, fontname="tiro")

    sh.commit()
    doc.save("paper/figures/fig2_pareto_frontier.pdf")
    page.get_pixmap(dpi=300).save("paper/figures/fig2_pareto_frontier.png")
    doc.close()

# Figure 3: Out-of-Scope Abstention Operating Curve
roc_b = res.get("abstention_roc_analysis", {})
if roc_b:
    pts = roc_b.get("operating_points", [])
    doc = pymupdf.open()
    page = doc.new_page(width=500, height=245)
    sh = page.new_shape()
    x0, y0, pw, ph = 55, 195, 415, 148
    for fv in (0, 5, 10, 15, 20):
        xx = x0 + (fv / 22.0) * pw
        sh.draw_line((xx, y0), (xx, y0 - ph))
        sh.finish(color=(0.86, 0.86, 0.86), width=0.5, dashes="[3 3] 0")
        page.insert_text((xx - 6, y0 + 12), f"{fv}%", fontsize=8, fontname="tiro")
    for tv in (50, 65, 80, 95, 100):
        yy = y0 - ((tv - 45.0) / 60.0) * ph
        sh.draw_line((x0, yy), (x0 + pw, yy))
        sh.finish(color=(0.86, 0.86, 0.86), width=0.5, dashes="[3 3] 0")
        page.insert_text((x0 - 26, yy + 3), f"{tv}%", fontsize=8, fontname="tiro")

    sh.draw_line((x0, y0), (x0 + pw, y0))
    sh.draw_line((x0, y0), (x0, y0 - ph))
    sh.finish(color=(0.15, 0.15, 0.15), width=0.9)
    page.insert_text((x0, 20), f"Out-of-Scope Abstention Operating Curve (Peak-BM25 AUROC = {roc_b.get('auroc_peak_bm25', 0.964)})", fontsize=10, fontname="tibo")
    page.insert_text((x0 + pw / 2 - 58, y0 + 27), "In-Scope False Refusal Rate (%)", fontsize=8.5, fontname="tiro")
    page.insert_text((14, y0 - ph / 2 + 36), "OOS Refusal (%)", fontsize=8.5, fontname="tiro", rotate=90)

    coords = [(x0 + (p["in_scope_fpr_pct"] / 22.0) * pw, y0 - ((p["oos_tpr_pct"] - 45.0) / 60.0) * ph, p["tau"]) for p in pts]
    for i in range(len(coords) - 1):
        sh.draw_line((coords[i][0], coords[i][1]), (coords[i + 1][0], coords[i + 1][1]))
        sh.finish(color=(0.17, 0.36, 0.56), width=1.8)
    for xx, yy, tau in coords:
        sh.draw_circle((xx, yy), 4.0)
        sh.finish(color=(0.1, 0.1, 0.1), fill=(0.17, 0.36, 0.56), width=0.7)
        lbl = "Prompt only" if tau == 0 else f"tau={tau}"
        page.insert_text((xx + 6, yy + (10 if tau == 12.5 else -3)), lbl, fontsize=7.5, fontname="tiro")

    sh.commit()
    doc.save("paper/figures/fig3_abstention_roc.pdf")
    page.get_pixmap(dpi=300).save("paper/figures/fig3_abstention_roc.png")
    doc.close()

# Figure 4: End-to-End 1.5B Exam Evaluation & Zero-Shot Physics Transfer
e2e = res.get("e2e_llm_benchmark", {}).get("summary", {})
ph = res.get("physics_zero_shot_transfer", {})
if e2e and ph:
    conds = e2e.get("conditions", {})
    u_raw, u_edg = ph.get("unit_raw_bm25", {}), ph.get("unit_edge_rrf", {})
    make_grouped_bar(
        "paper/figures/fig4_e2e_and_physics",
        "End-to-End Qwen2.5-1.5B Exam Eval (Left) & Zero-Shot Physics Transfer (Right)",
        ["Closed-Book", "Raw-PDF RAG", "Edge Unit-RRF", "Physics Raw", "Physics Edge"],
        [
            ("Pass / R@1 (%)", [conds["closed"]["problem_pass_pct"], conds["raw_rag"]["problem_pass_pct"], conds["edge_rag"]["problem_pass_pct"], u_raw.get("r1", 0), u_edg.get("r1", 0)]),
            ("SubAcc / MRR", [conds["closed"]["subtarget_acc_pct"], conds["raw_rag"]["subtarget_acc_pct"], conds["edge_rag"]["subtarget_acc_pct"], u_raw.get("mrr", 0) * 100, u_edg.get("mrr", 0) * 100]),
        ],
        ymax=108.0,
    )

print("\nGenerated figures in paper/figures/:", sorted(os.listdir("paper/figures")))
