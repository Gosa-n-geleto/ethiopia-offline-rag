import json, os
import numpy as np

print("Files in data/raw:", sorted(os.listdir("data/raw")) if os.path.exists("data/raw") else "MISSING")

with open("data/processed/e2e_exam_cases.json", encoding="utf-8") as f:
    cases = json.load(f)
with open("results/e2e_llm_benchmark.json", encoding="utf-8") as f:
    bench = json.load(f)

in_bm = np.array([c["max_bm25"] for c in cases["in_scope"]], dtype=float)
oos_bm = np.array([c["max_bm25"] for c in cases["out_of_scope"]], dtype=float)
in_pabs = np.array([r["edge_rag"]["abstained"] for r in bench["in_scope_records"]], dtype=bool)
oos_pabs = np.array([r["prompt_abstain"] for r in bench["oos_records"]], dtype=bool)

# Exact Mann-Whitney U / AUROC for OOD detection via peak BM25 (lower = more likely OOS)
auroc = float(np.mean(oos_bm[:, None] < in_bm[None, :]) + 0.5 * np.mean(oos_bm[:, None] == in_bm[None, :]))

print(f"\n=== OOD DETECTION CALIBRATION (n_in={len(in_bm)}, n_oos={len(oos_bm)}, Peak-BM25 AUROC={auroc:.3f}) ===")
print(f"{'Gate Rule':<26} {'OOS Refusal (TPR)':>18} {'In-Scope False Refusal (FPR)':>30}")
print("-" * 76)
rows = []
for tau in [0.0, 5.0, 6.0, 8.0, 10.0, 12.5]:
    label = "Prompt Only (tau=0)" if tau == 0.0 else f"Prompt OR PeakBM25 < {tau:.1f}"
    tpr = float(np.mean(oos_pabs | (oos_bm < tau))) * 100.0
    fpr = float(np.mean(in_pabs | (in_bm < tau))) * 100.0
    rows.append({"rule": label, "tau": tau, "oos_tpr_pct": round(tpr, 1), "in_scope_fpr_pct": round(fpr, 1)})
    print(f"{label:<26} {tpr:17.1f}% {fpr:29.1f}%")

with open("results/abstention_roc_analysis.json", "w", encoding="utf-8") as f:
    json.dump({"auroc_peak_bm25": round(auroc, 3), "operating_points": rows}, f, indent=2)
