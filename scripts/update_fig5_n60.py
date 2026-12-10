import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9.3,
    "axes.labelsize": 8.3, "xtick.labelsize": 7.4, "ytick.labelsize": 7.4,
    "legend.fontsize": 7.2, "figure.dpi": 300, "savefig.dpi": 300,
    "axes.spines.top": False, "axes.spines.right": False,
})

with open("results/e2e_4subject_60_eval.json", encoding="utf-8") as f:
    d = json.load(f)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.2))

# Panel A: Per-subject accuracy (n=15 each)
subs = ["chemistry", "physics", "biology", "mathematics"]
lbls = ["Chemistry", "Physics", "Biology", "Math"]
cb = [d["per_subject"][s]["cb_pct"] for s in subs]
rg = [d["per_subject"][s]["rag_pct"] for s in subs]
ca = [d["per_subject"][s]["calc_pct"] for s in subs]
x = np.arange(len(subs)); w = 0.25
for off, vals, name, col in [
    (-w, cb, "Closed-Book", "#486581"),
    (0,  rg, "Edge Unit-RRF RAG", "#c0392b"),
    (w,  ca, "RAG + AST Calc", "#2e7d32"),
]:
    bs = ax1.bar(x + off, vals, w, label=name, color=col)
    for b in bs:
        ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 1.5, f"{b.get_height():.0f}",
                 ha="center", va="bottom", fontsize=6.4)
ax1.set_xticks(x); ax1.set_xticklabels(lbls)
ax1.set_ylim(0, 96); ax1.set_ylabel("Accuracy (%)")
ax1.set_title("A. 1.5B Four-Subject Benchmark (n=60)")
ax1.legend(frameon=False, loc="upper left", ncol=1)

# Panel B: Quantitative (n=50) vs Conceptual (n=10)
groups = ["Quantitative\n(n=50)", "Conceptual\n(n=10)", "Overall\n(n=60)"]
q_o = [d["quantitative_only"], d["conceptual_only"], d["overall"]]
x2 = np.arange(len(groups))
for off, key, name, col in [
    (-w, "cb_pct", "Closed-Book", "#486581"),
    (0,  "rag_pct", "Edge Unit-RRF RAG", "#c0392b"),
    (w,  "calc_pct", "RAG + AST Calc", "#2e7d32"),
]:
    vals = [g[key] for g in q_o]
    bs = ax2.bar(x2 + off, vals, w, label=name, color=col)
    for b in bs:
        ax2.text(b.get_x() + b.get_width()/2, b.get_height() + 1.6, f"{b.get_height():.0f}%",
                 ha="center", va="bottom", fontsize=6.4)
ax2.set_xticks(x2); ax2.set_xticklabels(groups)
ax2.set_ylim(0, 116); ax2.set_ylabel("Accuracy (%)")
ax2.set_title("B. Calc Gain (+10 pp) vs. Concept Over-Trigger")
ax2.legend(frameon=False, loc="upper right", ncol=1)

fig.tight_layout(w_pad=2.2)
fig.savefig("paper_final/figures/fig5_e2e_and_calc.pdf", bbox_inches="tight", pad_inches=0.08)
fig.savefig("paper_final/figures/fig5_e2e_and_calc.png", bbox_inches="tight", pad_inches=0.08)
plt.close(fig)
print("Updated paper_final/figures/fig5_e2e_and_calc.pdf from n=60 benchmark.")
