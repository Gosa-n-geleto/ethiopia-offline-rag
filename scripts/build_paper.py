import json, os

os.makedirs("paper", exist_ok=True)

def load_j(name):
    p = os.path.join("results", name)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) and os.path.getsize(p) > 0 else {}

def tex_esc(s):
    return str(s).replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")

bib_text = r"""@article{robertson2009probabilistic,
  title={The Probabilistic Relevance Framework: BM25 and Beyond},
  author={Robertson, Stephen and Zaragoza, Hugo},
  journal={Foundations and Trends in Information Retrieval},
  volume={3}, number={4}, pages={333--389}, year={2009}
}
@inproceedings{cormack2009reciprocal,
  title={Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods},
  author={Cormack, Gordon V. and Clarke, Charles L. A. and Buettcher, Stefan},
  booktitle={Proceedings of ACM SIGIR}, pages={758--759}, year={2009}
}
@inproceedings{lewis2020retrieval,
  title={Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks},
  author={Lewis, Patrick and Perez, Ethan and Piktus, Aleksandra and others},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  volume={33}, pages={9459--9474}, year={2020}
}
@inproceedings{reimers2019sentence,
  title={Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks},
  author={Reimers, Nils and Gurevych, Iryna},
  booktitle={Proceedings of EMNLP}, pages={3982--3992}, year={2019}
}
@article{deerwester1990indexing,
  title={Indexing by Latent Semantic Analysis},
  author={Deerwester, Scott and Dumais, Susan T. and Furnas, George W. and Landauer, Thomas K. and Harshman, Richard},
  journal={Journal of the American Society for Information Science},
  volume={41}, number={6}, pages={391--407}, year={1990}
}
@article{kadavath2022language,
  title={Language Models (Mostly) Know What They Know},
  author={Kadavath, Saurav and Conerly, Tom and Askell, Amanda and others},
  journal={arXiv preprint arXiv:2207.05221}, year={2022}
}
@article{qwen2024qwen25,
  title={Qwen2.5 Technical Report},
  author={{Qwen Team}},
  journal={arXiv preprint arXiv:2412.15115}, year={2024}
}
@misc{gerganov2023llamacpp,
  title={llama.cpp: Inference of Meta's LLaMA Model in Pure C/C++},
  author={Gerganov, Georgi}, year={2023},
  howpublished={\url{https://github.com/ggerganov/llama.cpp}}
}
@book{moe2023chemistry,
  title={Chemistry Student Textbook: Grade 12},
  author={{Ministry of Education, Federal Democratic Republic of Ethiopia}},
  year={2023}, address={Addis Ababa, Ethiopia}
}
@book{moe2023physics,
  title={Physics Student Textbook: Grade 12},
  author={{Ministry of Education, Federal Democratic Republic of Ethiopia}},
  year={2023}, address={Addis Ababa, Ethiopia}
}
"""

with open("paper/references.bib", "w", encoding="utf-8") as f:
    f.write(bib_text)

fb = load_j("full_book_benchmark.json")
hr = load_j("hierarchical_rag_benchmark.json")
np_b = load_j("neural_pareto_benchmark.json")
e2e = load_j("e2e_llm_benchmark.json").get("summary", {})
ph = load_j("physics_zero_shot_transfer.json")

t1_lines = [f"{tex_esc(s['system'])} & {s['r1']:.1f}\\% & {s['r3']:.1f}\\% & {s['r5']:.1f}\\% & {s['mrr']:.3f} \\\\" for s in fb.get("systems", [])]
for e in hr.get("evaluations", []):
    if "Unit-Routed" in e.get("system", "") and e.get("window_mode") == "fixed":
        t1_lines.append(f"\\textbf{{{tex_esc(e['system'])}}} & \\textbf{{{e['r1']:.1f}\\%}} & \\textbf{{{e['r3']:.1f}\\%}} & \\textbf{{{e['r5']:.1f}\\%}} & \\textbf{{{e['mrr']:.3f}}} \\\\")
        break
t1_body = "\n".join(t1_lines)

t2_body = "\n".join(
    f"{tex_esc(it['system'])} & {it['ram_mb']:.1f} & {it['p50_ms']:.2f} & {it['r1']:.1f}\\% & {it['r3']:.1f}\\% & {it['mrr']:.3f} \\\\"
    for it in np_b.get("results", []) if it.get("mode") == "fixed"
)

conds = e2e.get("conditions", {})
t3_body = "\n".join(
    f"{tex_esc(conds[k]['label'])} & {conds[k]['subtarget_correct']}/{e2e['total_subtargets']} ({conds[k]['subtarget_acc_pct']:.1f}\\%) & "
    f"{conds[k]['problem_pass']}/{e2e['n_problems']} ({conds[k]['problem_pass_pct']:.1f}\\%) & "
    f"{conds[k]['false_abstain_pct']:.1f}\\% & {conds[k]['mean_lat_s']:.2f} \\\\"
    for k in ("closed", "raw_rag", "edge_rag")
)

ur, ue = ph["unit_raw_bm25"], ph["unit_edge_rrf"]
sr, se = ph["section_raw_bm25"], ph["section_edge_rrf"]
t4_body = "\n".join([
    f"Unit-Level ($n={ph['n_eval_unit']}$) & Raw PDF + Std BM25 & {ur['r1']:.1f}\\% & {ur['r3']:.1f}\\% & {ur['r5']:.1f}\\% & {ur['mrr']:.3f} & {ur['p50_ms']:.2f} \\\\",
    f"Unit-Level ($n={ph['n_eval_unit']}$) & Edge Unit-RRF (Ours) & {ue['r1']:.1f}\\% & {ue['r3']:.1f}\\% & {ue['r5']:.1f}\\% & {ue['mrr']:.3f} & {ue['p50_ms']:.2f} \\\\",
    "\\midrule",
    f"Section-Level ($n={ph['n_eval_section']}$) & Raw PDF + Std BM25 & {sr['r1']:.1f}\\% & {sr['r3']:.1f}\\% & {sr['r5']:.1f}\\% & {sr['mrr']:.3f} & {sr['p50_ms']:.2f} \\\\",
    f"Section-Level ($n={ph['n_eval_section']}$) & Edge Unit-RRF (Ours) & {se['r1']:.1f}\\% & {se['r3']:.1f}\\% & {se['r5']:.1f}\\% & {se['mrr']:.3f} & {se['p50_ms']:.2f} \\\\",
])
tex_template = r"""\documentclass[10pt,twocolumn]{article}
\usepackage[margin=0.72in]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{times}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{hyperref}
\usepackage{cite}
\usepackage{microtype}

\title{\textbf{Equation-Aware Hierarchical Edge Retrieval-Augmented Generation for Offline Secondary STEM Tutoring}}
\author{Gosa Negeso Geleto \qquad Dida Midekso\\
Department of Computer Science, Addis Ababa University, Addis Ababa, Ethiopia\\
\texttt{gosa.negeso@aau.edu.et}}
\date{}

\begin{document}
\maketitle

\begin{abstract}
Deploying Retrieval-Augmented Generation (RAG) tutors in offline rural secondary schools requires operating within strict hardware envelopes (under 4\,GB RAM, CPU-only inference, zero network access) while preserving dense scientific notation. Standard PDF extraction flattens chemical formulas and physical exponents into broken tokens, while dense neural bi-encoders consume over 4\,GB of memory. We present \textbf{Edge Equation-Aware Unit-Routed RRF}, a fully offline curriculum-grounded RAG architecture built for Ethiopian Grade 12 national exam preparation. Our pipeline pairs two-pass font-geometry script recovery with formula-preserving lexical-semantic indexing, latent semantic projection, and soft unit-centroid Reciprocal Rank Fusion (RRF), backed by a quantized 1.5B-parameter local language model (\texttt{Qwen2.5-1.5B-Instruct-Q4\_K\_M}). On the full Grade 12 Chemistry textbook ($558$ chunks, $n=80$ exam questions), our retriever improves Mean Reciprocal Rank (MRR) from $0.403$ to $0.543$ ($+34.7\%$) at $336.3$\,MB RAM and $5.01$\,ms median latency, cutting memory footprint by $13\times$ relative to a MiniLM dense baseline ($4{,}395.0$\,MB). Across $201$ in-scope and out-of-scope STEM queries, unnormalized hybrid confidence gating achieves $0.993$ AUROC, and end-to-end peak-BM25 gating reaches $0.964$ AUROC ($100.0\%$ out-of-scope refusal at $\tau=12.5$). Zero-shot transfer to the 186-page Grade 12 Physics textbook repairs $526$ script spans and achieves $90.7\%$ unit-level Recall@1 at $179.9$\,MB RAM and $1.59$\,ms latency.
\end{abstract}

\section{Introduction}
National secondary school leaving examinations in low-connectivity regions depend heavily on standardized government textbooks \cite{moe2023chemistry,moe2023physics}. While Retrieval-Augmented Generation (RAG) \cite{lewis2020retrieval} can ground small language models in authoritative curricula, mainstream RAG stacks assume cloud GPUs, multi-gigabyte neural embedding indices \cite{reimers2019sentence}, and clean prose corpora. In legacy x86\_64 school computer laboratories with 4\,GB RAM, three failures block deployment: (1) naive PDF extraction strips vertical bounding-box offsets, corrupting chemical formulas ($\text{CH}_3\text{COOH}$, $\text{Fe}^{3+}$) and exponents ($10^{-5}$); (2) neural bi-encoders exceed 4\,GB RAM before loading a generative LLM; and (3) small 1.5B models fabricate derivations on out-of-syllabus queries \cite{kadavath2022language}. We resolve these bottlenecks via geometric PDF script repair, unit-routed RRF \cite{cormack2009reciprocal}, calibrated lexical confidence gating, and local AVX2 inference via \texttt{llama.cpp} \cite{gerganov2023llamacpp}.

\section{Related Work}
Okapi BM25 \cite{robertson2009probabilistic} offers sub-millisecond CPU retrieval in minimal memory, while dense bi-encoders \cite{reimers2019sentence} capture semantic paraphrases at heavy memory cost. Reciprocal Rank Fusion (RRF) \cite{cormack2009reciprocal} merges heterogeneous rankers without score normalization, and Truncated Latent Semantic Analysis (LSA) \cite{deerwester1990indexing} provides compact orthogonal semantic smoothing. Selective abstention \cite{kadavath2022language} shows that prompt instructions alone are insufficient to prevent out-of-distribution hallucinations, motivating retrieval-calibrated refusal thresholds.

\section{System Architecture}
\textbf{Two-Pass Font-Geometry Script Recovery.} Pass 1 computes median span font size $s_{\text{med}}$ and baseline $y_{\text{med}}$ per line. Spans $t$ with $s_t < 0.84\,s_{\text{med}}$ and $|t| \le 5$ are mapped to Unicode superscripts ($\text{Fe}^{3+}$) if upward-shifted ($\Delta y < -1.2$\,pt, matching \texttt{[0-9+-]+}) or Unicode subscripts ($\text{H}_2\text{SO}_4$) if downward-shifted ($\Delta y > 1.5$\,pt, numeric). Pass 2 strips exercise blocks prior to chunking to eliminate evaluation leakage.

\textbf{Equation-Aware Hybrid Indexing and Unit-Routed RRF.} Chunks are indexed across (1) formula-preserving BM25 over section titles and bodies, (2) log-scaled TF-IDF enriched with 4-character subword n-grams, and (3) rank-16 SVD/LSA projection. Given $L_2$-normalized curriculum unit centroids $\mathbf{c}_u$, query unit probabilities $p(u \mid \mathbf{q}) = \text{softmax}(\mathbf{c}_u^\top \mathbf{q} / T)$ ($T=0.08$) modulate weighted RRF ($w_{\text{BM25}}=1.2$, $w_{\text{TFIDF}}=1.0$, $w_{\text{LSA}}=0.8$, $k_0=20$, $\lambda=1.5$):
\begin{equation}
S(d_i, \mathbf{q}) = \left(1 + \lambda\, p(u(d_i) \mid \mathbf{q})\right) \sum_{m=1}^{3} \frac{w_m}{k_0 + r_m(d_i, \mathbf{q})}.
\end{equation}

\textbf{Calibrated Lexical Confidence Gating.} Queries whose retrieval confidence falls below $\tau$ or whose grounded LLM output emits \texttt{INSUFFICIENT CONTEXT} trigger explicit abstention.

\section{Experimental Setup and Results}
We evaluate on the Ethiopian Grade 12 Chemistry textbook ($558$ chunks, $5$ units, $n=80$ section-linked questions) and test zero-shot transfer on Grade 12 Physics ($186$ pages, $26$ sections, $n=54$ questions) \cite{moe2023chemistry,moe2023physics}. End-to-end quantitative solving is evaluated on $14$ multi-step problems ($19$ sub-targets) plus $10$ out-of-scope STEM queries using \texttt{Qwen2.5-1.5B-Instruct-Q4\_K\_M} \cite{qwen2024qwen25} on an AVX2 CPU (`-c 2048 -t 8`, temperature $0.0$, `max_tokens=520`).

\textbf{Full-Book Retrieval Progression.} Table~\ref{tab:retrieval} and Figure~\ref{fig:ablation} show that script recovery, hybrid fusion, and soft unit routing ($95.0\%$ top-1 unit routing accuracy) raise Recall@1 from $26.2\%$ to $37.5\%$ and MRR from $0.403$ to $0.543$ ($+34.7\%$), improving both formula problems ($n=18$, MRR $0.613 \rightarrow 0.669$) and conceptual items ($n=15$, MRR $0.613 \rightarrow 0.633$).

\begin{table}[t]
\centering
\caption{Full-book Grade 12 Chemistry retrieval ablation ($n=80$ exam questions, $558$ chunks).}
\label{tab:retrieval}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lcccc}
\toprule
\textbf{Retrieval System} & \textbf{R@1} & \textbf{R@3} & \textbf{R@5} & \textbf{MRR} \\
\midrule
__T1__
\bottomrule
\end{tabular}}
\end{table}

\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{figures/fig1_retrieval_ablation.pdf}
\caption{Full-book Grade 12 Chemistry retrieval progression across $n=80$ exam questions.}
\label{fig:ablation}
\end{figure}

\textbf{Memory and Latency Pareto Frontier.} Table~\ref{tab:pareto} and Figure~\ref{fig:pareto} show that \texttt{all-MiniLM-L6-v2} dense retrieval consumes $4{,}395.0$\,MB RAM ($66.7$\,s build time), exceeding a 4\,GB hardware ceiling before loading an LLM. Edge Unit-RRF runs in $336.3$\,MB RAM ($13.1\times$ smaller) at $5.01$\,ms median latency ($4.7\times$ faster), while neuro-symbolic fusion reaches $0.638$ MRR when memory permits.

\begin{table}[t]
\centering
\caption{Accuracy, memory footprint, and median query latency on offline CPU hardware.}
\label{tab:pareto}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lccccc}
\toprule
\textbf{System} & \textbf{RAM (MB)} & \textbf{p50 (ms)} & \textbf{R@1} & \textbf{R@3} & \textbf{MRR} \\
\midrule
__T2__
\bottomrule
\end{tabular}}
\end{table}

\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{figures/fig2_pareto_frontier.pdf}
\caption{Retrieval MRR versus peak RAM footprint (log scale) relative to a 4\,GB hardware ceiling.}
\label{fig:pareto}
\end{figure}

\textbf{Abstention, End-to-End 1.5B Exam Eval, and Cross-Subject Transfer.} Across $201$ retrieval queries ($70$ in-scope, $131$ OOS), unnormalized hybrid gating achieves $0.993$ AUROC ($96.2\%$ OOS abstention). In end-to-end LLM evaluation ($n=24$), prompt grounding alone refuses only $50.0\%$ ($5/10$) of OOS queries, whereas peak-BM25 gating achieves $0.964$ AUROC and $100.0\%$ OOS refusal at $\tau=12.5$ (Figure~\ref{fig:roc}). Serving \texttt{Qwen2.5-1.5B-Instruct} consumes $1{,}671.6$\,MB RAM ($\approx 2.0$\,GB total with retriever). RAG grounding solves multi-step equilibrium problems missed closed-book while Edge Unit-RRF halves false abstentions vs.\ Raw-PDF RAG ($7.1\%$ vs.\ $14.3\%$, Table~\ref{tab:e2e}), though 1.5B quantized arithmetic plateaus around $28.6\%$--$35.7\%$ full-problem pass rate. Zero-shot transfer to Grade 12 Physics (Table~\ref{tab:physics}, Figure~\ref{fig:e2e}) repairs $526$ spans across $26$ sections and achieves $90.7\%$ unit-level R@1 ($179.9$\,MB RAM, $1.59$\,ms latency), while revealing that softer routing temperatures ($T \ge 0.25$) are preferable when introductory units share vocabulary with specialized chapters.

\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{figures/fig3_abstention_roc.pdf}
\caption{Out-of-scope STEM abstention operating curve across peak-BM25 thresholds $\tau$.}
\label{fig:roc}
\end{figure}

\begin{table}[t]
\centering
\caption{End-to-end quantitative Chemistry exam evaluation ($n=14$ problems, $19$ sub-targets) on \texttt{Qwen2.5-1.5B-Instruct-Q4\_K\_M}.}
\label{tab:e2e}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lcccc}
\toprule
\textbf{Condition} & \textbf{Sub-Target Acc} & \textbf{Pass Rate} & \textbf{False Abst.} & \textbf{Lat (s)} \\
\midrule
__T3__
\bottomrule
\end{tabular}}
\end{table}

\begin{table}[t]
\centering
\caption{Zero-shot cross-subject transfer on Grade 12 Physics ($186$ pages, $526$ repaired spans, $179.9$\,MB RAM).}
\label{tab:physics}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{llccccc}
\toprule
\textbf{Granularity} & \textbf{System} & \textbf{R@1} & \textbf{R@3} & \textbf{R@5} & \textbf{MRR} & \textbf{p50 (ms)} \\
\midrule
__T4__
\bottomrule
\end{tabular}}
\end{table}

\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{figures/fig4_e2e_and_physics.pdf}
\caption{End-to-end 1.5B exam evaluation (left) and zero-shot Grade 12 Physics transfer (right).}
\label{fig:e2e}
\end{figure}

\section{Conclusion}
Equation-aware PDF script recovery, unit-routed RRF, and calibrated lexical gating enable sub-6\,ms curriculum retrieval under $340$\,MB RAM and end-to-end 1.5B tutoring within $2.0$\,GB RAM. Pairing this retriever with a symbolic Python calculator tool call and adaptive routing temperatures forms a direct path toward high-accuracy offline STEM tutoring.

\bibliographystyle{plain}
\bibliography{references}
\end{document}
"""

final_tex = (
    tex_template
    .replace("__T1__", t1_body)
    .replace("__T2__", t2_body)
    .replace("__T3__", t3_body)
    .replace("__T4__", t4_body)
)
with open("paper/main.tex", "w", encoding="utf-8") as f:
    f.write(final_tex)
print("Saved paper/main.tex and paper/references.bib successfully.")
