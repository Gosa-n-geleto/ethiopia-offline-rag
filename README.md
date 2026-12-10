# Offline Equation-Aware Retrieval and Resource Analysis for Rural Secondary Science Tutoring

Official code, benchmark logs, and figure-generation scripts for:

> **Offline Equation-Aware Retrieval and Resource Analysis for Rural Secondary Science Tutoring**  
> Gosa Negeso Geleto, Dida Midekso Debela  
> Department of Computer Science, Addis Ababa University, Addis Ababa, Ethiopia

<p align="center">
  <img src="assets/fig1_architecture.png" alt="End-to-End Offline Tutoring Architecture" width="95%">
</p>

## Overview

This repository implements a **CPU-only, fully offline RAG tutoring pipeline** evaluated across all four Ethiopian Grade 12 Natural Science textbooks (**1,228 pages, 2,225 leak-free chunks, n = 314 questions**) and scaled across eight multi-grade books (**2,454 pages, 5,263 chunks**), paired with an **AST-sandboxed Python calculator** and auditable **off-grid solar + five-year ETB TCO** models.

## Headline Empirical Results

| Component | Key Metric | Resource Envelope |
| :--- | :--- | :--- |
| **Two-Pass Geometry Parser** | 3,972 script spans repaired; fragmentation cut **51.99% -> 4.7%** (Chem), **60.66% -> 7.07%** (Math) | CPU-only, zero OCR |
| **Chemistry Ablation (n = 80)** | Edge Unit-RRF: **0.471 MRR** (+16.9% vs. Raw BM25), **61.3% R@3** (Neuro-Symbolic RRF: 0.540) | **336.3 MB RAM**, **5.01 ms** p50 (13.1x less RAM than MiniLM) |
| **Unified 4-Book Index (n = 314)** | **90.8%** centroid accuracy (**93.6%** top-1); **0.893** Unit MRR (**0.975** Physics) | **299.9 MB RAM**, **7.84 ms** p50 |
| **3-Tier OOS Abstention** | **0.993** AUROC (excluded units), **0.964** (E2E STEM), **0.9053** (G12 English + ICT, 89.3% abstain) | Zero LLM calls on rejected queries |
| **8-Book Multi-Grade Scaling** | 2,454 pages, 5,263 chunks; **3.195 s** build, **120.56 MB** serialized index | **358.2 MB RSS**, **30.71 ms** p50 / 43.22 ms p95 |
| **Qwen2.5-1.5B + AST Calc (n = 60)** | **+10.0 pp** quant RAG lift (**22.0% -> 32.0%**, 41/50 valid AST); **100%** plain RAG vs. **60%** un-gated calc on conceptual items | 1,671.6-1,806.9 MB (single-slot) / 3,782.9 MB (8-thread server) |
| **Off-Grid Solar & 5-Year TCO** | 20 shared tablets / 500 students: **432.9 Wh/day**, **154.6 Wp** min PV (200 Wp rec.), **1.203 kWh** LiFePO4 | **997,500 ETB** (USD 6,650; +69.8% vs. 3-book print) |

## Repository Layout

```text
ethiopia-offline-rag/
??? assets/          # Publication figures (300-DPI PNG)
??? results/         # Raw JSON benchmark logs across all experiments
??? scripts/         # Parsing, indexing, evaluation, and figure scripts
??? requirements.txt
??? LICENSE
```

## Reproducibility

Official Ethiopian Ministry of Education textbook PDFs are **not redistributed** here. All raw JSON benchmark logs are archived in `results/` so every table and figure can be audited or regenerated directly.

```bash
python -m venv .venv
pip install -r requirements.txt

# Regenerate publication figures from included JSON logs
python scripts/build_final_figures.py
python scripts/update_fig5_n60.py

# Re-run full benchmarks (requires local Ministry of Education PDFs + local llama-server/GGUF for E2E)
python scripts/run_natsci_4book_benchmark.py
python scripts/run_pillar2_abstention_and_scaling.py
python scripts/run_pillar3_calc_eval.py
python scripts/run_e2e_4subject_60.py
```

## Evidence Boundaries

- **Empirically measured (CPU-only x86_64):** Parsing, retrieval, abstention, 8-book scaling, and `Qwen2.5-1.5B` + AST calculator benchmarks.
- **Deterministic scenario models:** Off-grid PV/battery sizing, serial FIFO queueing, and 5-year ETB TCO sensitivity.
- **Planned future work (not yet measured):** Physical Raspberry Pi 5 thermal/power trials, independent teacher grading, and IRB-approved classroom pilots.

## Citation

```bibtex
@misc{geleto2026offline,
  title={Offline Equation-Aware Retrieval and Resource Analysis for Rural Secondary Science Tutoring},
  author={Geleto, Gosa Negeso and Debela, Dida Midekso},
  year={2026},
  institution={Department of Computer Science, Addis Ababa University}
}
```

## License

Released under the [MIT License](LICENSE).
