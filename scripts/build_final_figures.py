import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.3,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

os.makedirs("paper_final/figures", exist_ok=True)

with open("results/natsci_4book_benchmark.json", encoding="utf-8") as f:
    b4 = json.load(f)
with open("results/pillar2_abstention_scaling.json", encoding="utf-8") as f:
    p2 = json.load(f)
with open("results/pillar3_calc_eval.json", encoding="utf-8") as f:
    p3 = json.load(f)

def save_fig(fig, stem):
    fig.savefig(f"paper_final/figures/{stem}.pdf", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(f"paper_final/figures/{stem}.png", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)

# 1. System Architecture Diagram
fig, ax = plt.subplots(figsize=(9.0, 3.3))
ax.set_xlim(0, 100); ax.set_ylim(0, 44); ax.axis("off")

def draw_box(x, y, w, h, title, body, fc, ec):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5,rounding_size=1.4",
                       linewidth=1.2, edgecolor=ec, facecolor=fc)
    ax.add_patch(p)
    ax.text(x + w/2, y + h - 2.2, title, ha="center", va="top",
            fontsize=8.0, fontweight="bold", color="#102a43")
    ax.text(x + w/2, y + h/2 - 1.6, body, ha="center", va="center",
            fontsize=6.8, color="#243b53", linespacing=1.26)

draw_box(1, 24, 19, 17, "1. Geometry Parser",
         "Baseline cluster\n(|dy| <= 5.5 pt)\nUnicode sub/sup\nHeader unit track", "#e6f2ff", "#1f6feb")
draw_box(1, 3, 19, 16, "2. Leak-Free Index",
         "Exercise strip +\nsignature purge\nSection anchoring\n4-book / 8-book", "#e6f2ff", "#1f6feb")
draw_box(24, 13, 22, 28, "3. Hybrid + Router",
         "Eq-aware BM25 +\n4-gram TF-IDF +\nRandomized LSA\nWeighted RRF +\nEntropy T_adapt", "#eef8f0", "#2e7d32")
draw_box(50, 24, 21, 17, "4. Confidence Gate",
         "Unnormalized C(q)\nAbstain if C < tau\nBlocks English/ICT\n& OOS queries", "#fff8e6", "#b26a00")
draw_box(50, 3, 21, 16, "5. 1.5B + AST Calc",
         "Qwen2.5-1.5B Q4\nSandboxed <calc>\nFIFO queue (1+9)\n< 4 GB RAM cap", "#f5efff", "#6a1b9a")
draw_box(75, 13, 23.5, 28, "6. Solar School Node",
         "Cited textbook unit\nExact math output\n20 shared tablets\n155 Wp PV / 1.2 kWh\nZero internet req.", "#eef4fb", "#2b5c8f")

akw = dict(arrowstyle="-|>", mutation_scale=11, lw=1.15, color="#486581")
for x0, y0, x1, y1 in [
    (20.6, 32, 23.4, 30), (20.6, 11, 23.4, 19),
    (46.6, 31, 49.4, 32), (46.6, 19, 49.4, 11),
    (71.6, 32, 74.4, 30), (71.6, 11, 74.4, 20),
]:
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), **akw))
save_fig(fig, "fig1_architecture")

# 2. 4-Book Natural Science Fragmentation & Unit MRR
subs = [s["subject"].capitalize() for s in b4["per_subject"]]
raw_f = [s["raw_frag_pct"] for s in b4["per_subject"]]
cln_f = [s["clean_frag_pct"] for s in b4["per_subject"]]
u_raw = [s["unit_eval"]["raw_bm25"]["mrr"] for s in b4["per_subject"]]
u_adp = [s["unit_eval"]["unit_rrf_adapt"]["mrr"] for s in b4["per_subject"]]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.0))
x = np.arange(len(subs)); w = 0.35
b1 = ax1.bar(x - w/2, raw_f, w, label="Raw Line Extract", color="#c0392b", alpha=0.88)
b2 = ax1.bar(x + w/2, cln_f, w, label="Geometry Snapped", color="#2b5c8f")
for bar in list(b1) + list(b2):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.2, f"{bar.get_height():.1f}%",
             ha="center", va="bottom", fontsize=6.8)
ax1.set_xticks(x); ax1.set_xticklabels(subs); ax1.set_ylim(0, 72)
ax1.set_ylabel("Short-Line Fragmentation (%)")
ax1.set_title("A. Script Fragmentation Reduction (4 Books)")
ax1.legend(frameon=False, loc="upper left")

b3 = ax2.bar(x - w/2, u_raw, w, label="Raw PDF + BM25", color="#829ab1")
b4b = ax2.bar(x + w/2, u_adp, w, label="Adaptive Unit-RRF", color="#2e7d32")
for bar in list(b3) + list(b4b):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.006, f"{bar.get_height():.3f}",
             ha="center", va="bottom", fontsize=6.5)
ax2.set_xticks(x); ax2.set_xticklabels(subs); ax2.set_ylim(0.78, 1.03)
ax2.set_ylabel("Unit-Level MRR")
ax2.set_title("B. Grade 12 Natural Science Unit MRR")
ax2.legend(frameon=False, loc="lower right")
fig.tight_layout(w_pad=2.2)
save_fig(fig, "fig2_4book_natsci")

# 3. Neural Memory Pareto (Chemistry n=80) + Adaptive Temperature Sweep
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.2))
pts = [
    (336.3, 0.403, "A: Raw+BM25 (0.403)", (8, -10), "#486581"),
    (336.3, 0.471, "I: Edge Unit-RRF (0.471)", (8, 5), "#2e7d32"),
    (4395.0, 0.476, "N1: Raw+MiniLM (0.476)", (-132, -13), "#c0392b"),
    (4395.0, 0.506, "N2: Clean+MiniLM (0.506)", (-138, 1), "#8e24aa"),
    (4395.0, 0.540, "K: Neuro-RRF (0.540)", (-122, 10), "#b26a00"),
]
ax1.set_xscale("log")
for ram, mrr, lbl, off, col in pts:
    ax1.scatter([ram], [mrr], s=52, color=col, zorder=5)
    ax1.annotate(lbl, (ram, mrr), xytext=off, textcoords="offset points",
                 fontsize=6.8, color=col, fontweight="bold")
ax1.axvline(4096, ls="--", lw=1.1, color="#c0392b", label="4 GB Cap")
ax1.set_xticks([250, 500, 1000, 2000, 4096])
ax1.get_xaxis().set_major_formatter(plt.ScalarFormatter())
ax1.set_xticklabels(["250M", "500M", "1G", "2G", "4G"])
ax1.set_xlim(210, 6200); ax1.set_ylim(0.36, 0.585)
ax1.set_xlabel("Peak RAM Footprint (Log Scale)")
ax1.set_ylabel("Full-Book Chemistry MRR")
ax1.set_title("A. Accuracy vs. Memory Pareto (n=80)")
ax1.legend(frameon=False, loc="lower center")

temps = ["0.08", "0.15", "0.25", "0.5", "1.0"]
tx = np.arange(len(temps) + 1)
tlbls = ["0.08", "0.15", "0.25", "0.50", "1.0", "Adapt"]
for sid, lbl, mk, col in [
    ("chemistry", "Chemistry", "o", "#2b5c8f"),
    ("physics", "Physics", "s", "#2e7d32"),
    ("mathematics", "Mathematics", "^", "#b26a00"),
]:
    vals = [b4["temp_sweep"][sid][t]["mrr"] for t in temps] + [b4["temp_sweep"][sid]["adaptive"]["mrr"]]
    ax2.plot(tx, vals, marker=mk, lw=1.6, color=col, label=lbl)
ax2.set_xticks(tx); ax2.set_xticklabels(tlbls)
ax2.set_xlabel("Routing Temperature T vs. Adaptive")
ax2.set_ylabel("Section-Level MRR")
ax2.set_ylim(0.70, 0.94)
ax2.set_title("B. Temperature Sensitivity & Adaptive Fix")
ax2.legend(frameon=False, loc="lower right")
fig.tight_layout(w_pad=2.2)
save_fig(fig, "fig3_temp_and_pareto")

# 4. In-Grade Non-STEM Abstention + 1-to-8 Book Scaling
ab = p2["abstention"]
sc = p2["scaling"]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 3.0))

if all(k in ab for k in ("mean_conf_stem", "mean_conf_english", "mean_conf_ict")):
    cats = [f"G12 STEM\n(n={ab['n_in_scope_stem']})", f"G12 English\n(n={ab['n_oos_english']})", f"G12 ICT\n(n={ab['n_oos_ict']})"]
    means = [ab["mean_conf_stem"], ab["mean_conf_english"], ab["mean_conf_ict"]]
    bars = ax1.bar(cats, means, width=0.48, color=["#2e7d32", "#c0392b", "#e67e22"])
    ax1.axhline(ab["best_tau"], ls="--", lw=1.15, color="#102a43",
                label=f"tau={ab['best_tau']:.3f} (AUC={ab['auroc_combined']:.3f})")
    for b, v in zip(bars, means):
        ax1.text(b.get_x() + b.get_width()/2, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax1.set_ylim(0, max(means) * 1.25)
    ax1.set_ylabel("Mean Unnormalized Confidence")
    ax1.set_title("A. In-Grade Non-STEM Separation")
    ax1.legend(frameon=False, loc="upper right")
else:
    cats = ["AUROC\nCombined", "AUROC\nvs. Eng", "AUROC\nvs. ICT", "STEM\nAccept", "Non-STEM\nAbstain"]
    vals = [ab["auroc_combined"]*100, ab["auroc_vs_english"]*100, ab["auroc_vs_ict"]*100, ab["in_scope_accept_pct"], ab["oos_abstain_pct"]]
    bars = ax1.bar(cats, vals, width=0.52, color=["#2b5c8f", "#5c8ab8", "#7b8794", "#2e7d32", "#c0392b"])
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width()/2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.0)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Score (%)")
    ax1.set_title(f"A. In-Grade Non-STEM Abstention (tau={ab['best_tau']:.3f})")

t_lbls = [f"{r['n_books']} bk\n({r['pages']}p)" for r in sc]
rss_v = [r["rss_mb"] for r in sc]
p50_v = [r["p50_ms"] for r in sc]
x_sc = np.arange(len(sc))
l1 = ax2.plot(x_sc, rss_v, marker="o", lw=1.8, color="#2b5c8f", label="Process RSS (MB)")
ax2.set_ylabel("Process RSS (MB)", color="#2b5c8f")
ax2.tick_params(axis="y", labelcolor="#2b5c8f")
ax2.set_ylim(0, 500)
ax2.set_xticks(x_sc); ax2.set_xticklabels(t_lbls, fontsize=6.8)
ax2_r = ax2.twinx()
ax2_r.spines["top"].set_visible(False)
l2 = ax2_r.plot(x_sc, p50_v, marker="s", lw=1.8, ls="--", color="#2e7d32", label="Median Latency (ms)")
ax2_r.set_ylabel("Median CPU Latency (ms)", color="#2e7d32")
ax2_r.tick_params(axis="y", labelcolor="#2e7d32")
ax2_r.set_ylim(0, 42)
ax2.set_title("B. 1-to-8 Book Scaling (<= 358 MB RSS)")
lines = l1 + l2
ax2.legend(lines, [l.get_label() for l in lines], frameon=False, loc="upper left")
fig.tight_layout(w_pad=2.4)
save_fig(fig, "fig4_abstention_scaling")

# 5. End-to-End 1.5B Baseline & Calculator Diagnostics
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 3.0))
conds = ["Closed-Book", "Raw-PDF RAG", "Edge Unit-RRF"]
pass_r = [28.6, 35.7, 28.6]
sub_r = [31.6, 31.6, 26.3]
fab_r = [0.0, 14.3, 7.1]
xc = np.arange(len(conds)); w = 0.25
for off, vals, lbl, col in [
    (-w, pass_r, "Pass Rate (%)", "#2b5c8f"),
    (0, sub_r, "Sub-Target (%)", "#2e7d32"),
    (w, fab_r, "False Abst. (%)", "#c0392b"),
]:
    bs = ax1.bar(xc + off, vals, w, label=lbl, color=col)
    for b in bs:
        ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 1.0, f"{b.get_height():.1f}",
                 ha="center", va="bottom", fontsize=6.4)
ax1.set_xticks(xc); ax1.set_xticklabels(conds)
ax1.set_ylim(0, 46); ax1.set_ylabel("Percentage (%)")
ax1.set_title("A. 1.5B Quantitative Baseline (n=14)")
ax1.legend(frameon=False, loc="upper right", ncol=1)

c_inv = p3.get("calc_invoked", 9)
c_val = p3.get("calc_valid_eval", 9)
n_tot = p3.get("n_cases", 14)
no_tag = n_tot - c_inv
cats_c = ["<calc> Invoked\n& Valid AST", "Omitted <calc>\nTag (Text Only)", "LLM Peak RAM\n(% of 4 GB Cap)"]
vals_c = [100.0 * c_val / n_tot, 100.0 * no_tag / n_tot, 100.0 * p3.get("llm_peak_rss_mb", 1806.9) / 4096.0]
bars_c = ax2.bar(cats_c, vals_c, width=0.48, color=["#2e7d32", "#e67e22", "#6a1b9a"])
for b, v in zip(bars_c, vals_c):
    ax2.text(b.get_x() + b.get_width()/2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5)
ax2.set_ylim(0, 82); ax2.set_ylabel("Share (%)")
ax2.set_title("B. AST Calculator & Memory Profile")
fig.tight_layout(w_pad=2.2)
save_fig(fig, "fig5_e2e_and_calc")

# 6. Solar Energy Sizing & Five-Year Economic TCO Scenarios
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.1))
clients = ["10 Tablets", "20 Tablets", "50 Tablets"]
wh_day = [256.5, 432.9, 962.4]
pv_wp = [91.6, 154.6, 343.7]
xs = np.arange(len(clients)); ws = 0.34
b_wh = ax1.bar(xs - ws/2, wh_day, ws, label="Daily Demand (Wh/day)", color="#2b5c8f")
b_pv = ax1.bar(xs + ws/2, pv_wp, ws, label="Min. Solar PV (Wp)", color="#e67e22")
for b in list(b_wh) + list(b_pv):
    ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 18, f"{b.get_height():.0f}",
             ha="center", va="bottom", fontsize=6.8)
ax1.set_xticks(xs); ax1.set_xticklabels(clients)
ax1.set_ylim(0, 1120); ax1.set_ylabel("Wh/day  |  Wp")
ax1.set_title("A. Off-Grid Solar & Demand Scaling")
ax1.legend(frameon=False, loc="upper left")

scen = ["Print Base\n(3 Books)", "Print\n(2 Reprints)", "Digital Base\n(150 ETB/$)", "Digital High\nPrices", "Digital High\n+220 ETB/$"]
etb_k = [587.5, 992.5, 997.5, 1492.5, 2189.0]
cols_t = ["#486581", "#829ab1", "#2e7d32", "#e67e22", "#c0392b"]
bt = ax2.bar(np.arange(len(scen)), etb_k, width=0.52, color=cols_t)
for b, v in zip(bt, etb_k):
    ax2.text(b.get_x() + b.get_width()/2, v + 45, f"{v:.0f}k", ha="center", va="bottom", fontsize=7.0)
ax2.set_xticks(np.arange(len(scen))); ax2.set_xticklabels(scen, fontsize=6.6)
ax2.set_ylim(0, 2520); ax2.set_ylabel("5-Year Expenditure (Thousands ETB)")
ax2.set_title("B. 5-Year School TCO Sensitivity (500 Students)")
fig.tight_layout(w_pad=2.2)
save_fig(fig, "fig6_solar_and_tco")

print("Generated all 6 crisp 300-DPI vector figures in paper_final/figures/.")
