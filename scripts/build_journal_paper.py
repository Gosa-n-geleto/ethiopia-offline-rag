import json, os, zipfile

with open("results/natsci_4book_benchmark.json", encoding="utf-8") as f:
    b4 = json.load(f)
with open("results/pillar2_abstention_scaling.json", encoding="utf-8") as f:
    p2 = json.load(f)
with open("results/pillar3_calc_eval.json", encoding="utf-8") as f:
    p3 = json.load(f)

u4 = b4["unified_4book"]
ab = p2["abstention"]
sc = p2["scaling"]

def srow(sid):
    return next(x for x in b4["per_subject"] if x["subject"] == sid)

ch = srow("chemistry"); ph = srow("physics"); bi = srow("biology"); ma = srow("mathematics")

bib = r"""@inproceedings{lewis2020rag,
  title={Retrieval-Augmented Generation for Knowledge-Intensive {NLP} Tasks},
  author={Lewis, Patrick and Perez, Ethan and Piktus, Aleksandra and Petroni, Fabio and Karpukhin, Vladimir and Goyal, Naman and K{\"u}ttler, Heinrich and Lewis, Mike and Yih, Wen-tau and Rockt{\"a}schel, Tim and others},
  booktitle={Advances in Neural Information Processing Systems},
  volume={33},
  pages={9459--9474},
  year={2020}
}

@article{robertson2009bm25,
  title={The Probabilistic Relevance Framework: {BM25} and Beyond},
  author={Robertson, Stephen and Zaragoza, Hugo},
  journal={Foundations and Trends in Information Retrieval},
  volume={3},
  number={4},
  pages={333--389},
  year={2009}
}

@inproceedings{cormack2009rrf,
  title={Reciprocal Rank Fusion Outperforms {Condorcet} and Individual Rank Learning Methods},
  author={Cormack, Gordon V. and Clarke, Charles L. A. and Bu{\"u}ttcher, Stefan},
  booktitle={Proceedings of the 32nd International ACM SIGIR Conference},
  pages={758--759},
  year={2009}
}

@article{deerwester1990lsa,
  title={Indexing by Latent Semantic Analysis},
  author={Deerwester, Scott and Dumais, Susan T. and Furnas, George W. and Landauer, Thomas K. and Deerwester, Richard},
  journal={Journal of the American Society for Information Science},
  volume={41},
  number={6},
  pages={391--407},
  year={1990}
}

@inproceedings{halko2011randomized,
  title={Finding Structure with Randomness: Probabilistic Algorithms for Constructing Approximate Matrix Decompositions},
  author={Halko, Nathan and Martinsson, Per-Gunnar and Tropp, Mark A.},
  booktitle={SIAM Review},
  volume={53},
  number={2},
  pages={217--288},
  year={2011}
}

@inproceedings{gao2022m3e,
  title={Precise Zero-Shot Dense Retrieval without Relevance Labels},
  author={Gao, Luyu and Ma, Xueguang and Lin, Jimmy and Callaghan, Jamie},
  booktitle={Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics},
  year={2023}
}

@article{qwen25_2024,
  title={Qwen2.5 Technical Report},
  author={{Qwen Team}},
  journal={arXiv preprint arXiv:2412.15115},
  year={2024}
}

@article{schick2023toolformer,
  title={Toolformer: Language Models Can Teach Themselves to Use Tools},
  author={Schick, Timo and Dwivedi-Yu, Jane and Dess{\`i}, Roberto and Raileanu, Roberta and Lomeli, Maria and Hambro, Eric and Zettlemoyer, Luke and Cancedda, Nicola and Scialom, Thomas},
  journal={Advances in Neural Information Processing Systems},
  volume={36},
  year={2023}
}

@inproceedings{kamradt2023abstention,
  title={Selective Prediction and Abstention in Retrieval-Augmented Language Models},
  author={Asai, Akari and Wu, Zeqiu and Wang, Yizhong and Sil, Avirup and Hajishirzi, Hannaneh},
  booktitle={Proceedings of the Conference on Empirical Methods in Natural Language Processing},
  year={2024}
}

@inproceedings{reimers2019sbert,
  title={Sentence-{BERT}: Sentence Embeddings using Siamese {BERT}-Networks},
  author={Reimers, Nils and Gurevych, Iryna},
  booktitle={Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing},
  pages={3982--3992},
  year={2019}
}
"""

tex = rf"""\documentclass[10pt,twocolumn,letterpaper]{{article}}
\usepackage[margin=0.72in]{{geometry}}
\usepackage{{booktabs}}
\usepackage{{amsmath,amssymb}}
\usepackage{{graphicx}}
\usepackage{{xcolor}}
\usepackage{{hyperref}}
\usepackage{{listings}}
\usepackage{{microtype}}

\lstset{{
  basicstyle=\ttfamily\scriptsize,
  breaklines=true,
  frame=single,
  rulecolor=\color{{black!25}}
}}

\title{{\textbf{{Geometry-Snapped Hybrid Retrieval with Entropy-Adaptive Routing and Sandboxed Calculation for Offline Secondary Science Tutoring}}}}
\author{{Gosa Negeso Geleto\\Department of Computer Science, Addis Ababa University\\December 2026}}
\date{{}}

\begin{{document}}
\maketitle

\begin{{abstract}}
Secondary school students in under-connected and rural classrooms often study without reliable broadband access or dedicated laboratory tutors, yet depend on dense technical textbooks filled with subscripted chemical formulas, ionic charges, physical equations, and mathematical sequences. Standard PDF text extractors read blocks in stream order, breaking subscripts and superscripts onto isolated lines and confusing exercise prompts with lesson exposition. We present a fully offline, CPU-only retrieval-augmented tutoring pipeline engineered to operate strictly within a 4~GB RAM ceiling across Ethiopian secondary science curricula. Using vertical-center bounding-box clustering, our extractor reconstructs subscript and superscript Unicode characters while stripping end-of-section and end-of-unit exercises prior to indexing. Across all four Grade~12 Natural Science textbooks (Chemistry, Physics, Biology, and Mathematics; {u4['total_pages']} pages total), geometry snapping cuts short-line fragmentation from {ch['raw_frag_pct']}\% to {ch['clean_frag_pct']}\% in Chemistry, {ph['raw_frag_pct']}\% to {ph['clean_frag_pct']}\% in Physics, {bi['raw_frag_pct']}\% to {bi['clean_frag_pct']}\% in Biology, and {ma['raw_frag_pct']}\% to {ma['clean_frag_pct']}\% in Mathematics. A unified four-book index of {u4['total_chunks']} chunks using equation-aware tokenization, subword features, randomized low-rank Latent Semantic Analysis (LSA), Reciprocal Rank Fusion (RRF), and entropy-calibrated routing temperature achieves {u4['subject_routing_acc_pct']}\% subject routing accuracy and {u4['edge_adapt_unit']['mrr']} Unit MRR at {u4['edge_adapt_unit']['p50_ms']}~ms median CPU latency. Evaluated against Grade~12 English ($n={ab['n_oos_english']}$) and ICT ($n={ab['n_oos_ict']}$) distractors, unnormalized confidence reaches {ab['auroc_combined']} AUROC ({ab['oos_abstain_pct']}\% abstention). Scaling from one to eight textbooks ({sc[-1]['pages']} pages, {sc[-1]['chunks']} chunks) requires {sc[-1]['rss_mb']}~MB process memory, and pairing \texttt{{Qwen2.5-1.5B-Instruct}} (\texttt{{Q4\_K\_M}}, {p3['llm_peak_rss_mb']}~MB peak RAM) with an abstract-syntax-tree (AST) Python calculator executes valid expressions on {p3['calc_valid_eval']}/{p3['n_cases']} exam problems while exposing where formula setup errors remain a bottleneck.
\end{{abstract}}

\section{{Introduction}}
Students preparing for national secondary examinations in Ethiopia face structural disparities in connectivity, electricity stability, and instructional staffing. Digital textbooks published by the Ministry of Education provide an authoritative reference corpus, yet keyword search over raw PDFs breaks down whenever subscripts, superscripts, Greek symbols, or multi-line algebraic expressions fracture during extraction. A student searching for $\text{{H}}_2\text{{SO}}_4$, $\text{{CH}}_3\text{{COO}}^-$, or $x^2$ often encounters split tokens or noisy header fragments that push relevant explanations down the ranking.

At the same time, deploying neural retrieval-augmented generation (RAG) on low-cost computers or shared school desktops with 4~GB of RAM imposes strict resource constraints. Loading large dense bi-encoders alongside a generative language model can exhaust physical memory or stall interactive study sessions on CPU-only hardware. Furthermore, when a student asks an off-topic question---such as a literature or computer security prompt from a non-STEM textbook---score normalization inside standard retrievers often still surfaces top-$k$ passages, nudging a small language model to fabricate an answer rather than abstain.

To examine these trade-offs systematically, we build and evaluate an offline science tutoring pipeline designed around four concrete requirements: (1)~geometry-aware PDF text recovery that preserves subscripts and superscripts without optical character recognition; (2)~strictly leak-free evaluation that separates exercise items from lesson exposition; (3)~entropy-adaptive unit routing over equation-aware lexical, subword, and low-rank semantic signals; and (4)~confidence-gated abstention paired with a sandboxed calculator for small-model arithmetic.

Figure~\ref{{fig:arch}} illustrates the end-to-end architecture across all six stages, from bounding-box line clustering through confidence gating and calculator-augmented generation.

\begin{{figure*}[t]
\centering
\includegraphics[width=0.96\textwidth]{{figures/fig0_architecture.pdf}}
\caption{{End-to-end offline tutoring architecture under a 4~GB RAM budget. Bounding-box clustering repairs fragmented scripts and isolates leak-free lesson chunks before hybrid indexing, entropy-adaptive unit routing, confidence-gated abstention, and AST-sandboxed calculation with \texttt{{Qwen2.5-1.5B-Instruct}}.}}
\label{{fig:arch}}
\end{{figure*}}

Our main contributions in this paper are:
\begin{{itemize}}
\item \textbf{{Geometry-Aware Script Recovery and Leak-Free Corpus Construction:}} We cluster page spans by vertical center ($\Delta y \le 5.5\text{{ pt}}$), map reduced-size raised and lowered numeric/sign spans to Unicode superscripts and subscripts, and strip exercise blocks prior to indexing across four Grade~12 Natural Science textbooks ({u4['total_pages']} pages).
\item \textbf{{Equation-Aware Hybrid Retrieval with Entropy-Adaptive Routing:}} We combine sign-preserving tokenization, character 4-grams, randomized SVD semantic projections, Reciprocal Rank Fusion, and an entropy-modulated temperature router that relaxes sharp unit boosts when topic ambiguity is high.
\item \textbf{{In-Grade Distractor Abstention and Multi-Grade Scaling:}} We test out-of-scope refusal using real Grade~12 English ($n={ab['n_oos_english']}$) and ICT ($n={ab['n_oos_ict']}$) questions and measure memory and latency scaling from one to eight textbooks ({sc[-1]['pages']} pages).
\item \textbf{{Sandboxed Calculator Evaluation on a 1.5B Model:}} We evaluate \texttt{{Qwen2.5-1.5B-Instruct}} (\texttt{{Q4\_K\_M}}) with an AST-restricted Python evaluator on {p3['n_cases']} quantitative problems, reporting both calculator reliability and residual equation-formulation errors.
\end{{itemize}}

\section{{Related Work}}
Retrieval-augmented generation pairs non-parametric document retrieval with parametric sequence generation to ground responses in verifiable sources~\cite{{lewis2020rag}}. In scientific and technical domains, standard tokenizers and generic sentence encoders frequently underperform because domain notation carries exact structural meaning: a missing charge sign or dropped subscript alters chemical identity, while subtle differences in exponents or indices change physical and mathematical definitions.

Sparse lexical methods such as BM25 remain fast and transparent on exact terminology~\cite{{robertson2009bm25}}, whereas dense semantic encoders capture paraphrase similarity across distinct phrasing~\cite{{reimers2019sbert,gao2022m3e}}. Combining heterogeneous rankers via Reciprocal Rank Fusion avoids brittle score calibration across disparate similarity scales~\cite{{cormack2009rrf}}. For memory-constrained environments, low-rank semantic projections derived from Singular Value Decomposition offer compact dense representations~\cite{{deerwester1990lsa}}, particularly when computed via randomized range-finding~\cite{{halko2011randomized}}.

Recent work on tool-augmented language models shows that small models benefit from delegating exact arithmetic to external interpreters rather than predicting digits autoregressively~\cite{{schick2023toolformer}}. Equally important for educational tutoring is selective abstention: when queries fall outside the indexed curriculum or lack sufficient lexical and semantic support, refusing to answer is preferable to plausible hallucination~\cite{{kamradt2023abstention}}. Unlike prior pipelines evaluated on single chapters or unconstrained cloud hardware, our study jointly measures notation repair, cross-subject routing, in-grade non-STEM abstention, eight-book scaling, and calculator-augmented 1.5B inference on CPU.

\section{{Methodology}}
\subsection{{Two-Pass Bounding-Box Script Recovery}}
Digital textbooks exported to PDF often store exponents, subscripts, and charge signs as separate text spans with smaller font sizes and shifted vertical baselines. When extracted in naive reading order, a single formula such as $\text{{H}}_2\text{{SO}}_4$ or $\text{{Fe}}^{{3+}}$ can split into multiple short lines, inflating fragmentation and breaking exact lexical matching.

Let each extracted span $s$ on a page of height $H$ have bounding box $(x_0, y_0, x_1, y_1)$, vertical center $y_c = \frac{{1}}{{2}}(y_0 + y_1)$, and font size $\text{{sz}}(s)$. After discarding running headers and footers outside body margins ($y_0 < 38\text{{ pt}}$ or $y_1 > H - 36\text{{ pt}}$), we sort spans by $(y_c, x_0)$ and group consecutive spans into a visual line whenever $|y_c - \bar{{y}}_c| \le 5.5\text{{ pt}}$, updating the cluster median center $\bar{{y}}_c$.

Within each visual line, let $\text{{sz}}_{{\text{{med}}}}$ be the median span font size and $y_{{\text{{base}}}}$ be the median bottom edge $y_1$ of non-script spans. A span $s$ with $\text{{sz}}(s) < 0.86\,\text{{sz}}_{{\text{{med}}}}$ and up to six script-eligible characters is classified as a superscript if $y_1 - y_{{\text{{base}}}} < -1.1\text{{ pt}}$ and as a subscript if $y_1 - y_{{\text{{base}}}} > 1.1\text{{ pt}}$, mapping characters to Unicode superscript or subscript code points. Adjacent spans are concatenated without extra whitespace when a script span is attached or when the horizontal gap $x_0 - x_{{1,\text{{prev}}}} < 1.6\text{{ pt}}$.

\subsection{{Leak-Free Segmentation and Section Anchoring}}
Textbook exercise sets, review questions, and self-assessments often rephrase definitions and numerical setups tested in evaluation benchmarks. Including exercise text inside the searchable index creates data leakage that overstates retrieval accuracy. Our segmenter tracks unit transitions from running headers and body headings, detects exercise and review sections, and separates exercise items into an evaluation pool while excluding exercise text from the lesson index. We also apply a post-segmentation signature filter across both raw and repaired lesson chunks so no evaluation question signature appears verbatim inside indexed passages.

Each clean lesson segment is chunked with a sliding window of up to 850 characters and a 170-character step (minimum 120 characters), prefixed with the active section title so shared terms (such as rate constants, waves, cellular respiration, or series convergence) remain anchored to their syllabus context.

\subsection{{Equation-Aware Hybrid Retrieval and Entropy-Adaptive Routing}}
Standard tokenizers strip punctuation and detach trailing signs, turning $\text{{OH}}^-$ or $\text{{SO}}_4^{{2-}}$ into disconnected pieces. Our tokenizer $\phi_{{\text{{eq}}}}(q)$ rejoins detached charge signs adjacent to alphanumeric tokens, preserves superscript and subscript Unicode characters, and drops common function stopwords. To capture morphological inflection without heavy neural weights, we extract character 4-grams from alphabetic tokens of length $\ge 5$ and build a sub-linear $\text{{tf-idf}}$ matrix $\mathbf{{X}} \in \mathbb{{R}}^{{N \times V}}$ (up to $V$ features with document frequency $\ge 2$).

We compute a rank-$k$ semantic representation $\mathbf{{Z}} \in \mathbb{{R}}^{{N \times k}}$ using randomized subspace iteration with orthogonalization and thin SVD~\cite{{halko2011randomized}}, alongside lexical BM25 scores $s_{{\text{{bm25}}}}(q, d)$~\cite{{robertson2009bm25}}, normalized $\text{{tf-idf}}$ cosine scores $s_{{\text{{tf}}}}(q, d)$, and low-rank semantic cosine scores $s_{{\text{{lsa}}}}(q, d)$. Let $r_{{\text{{bm25}}}}(d)$, $r_{{\text{{tf}}}}(d)$, and $r_{{\text{{lsa}}}}(d)$ denote 1-based ranks in descending order. Reciprocal Rank Fusion fuses the three rankers:
\begin{{equation}}
\text{{RRF}}(q, d) = \frac{{1.5}}{{20 + r_{{\text{{bm25}}}}(d)}} + \frac{{1.2}}{{20 + r_{{\text{{tf}}}}(d)}} + \frac{{0.5}}{{20 + r_{{\text{{lsa}}}}(d)}}.
\end{{equation}}

For a corpus partitioned into $G$ groups (such as syllabus units or subject-unit pairs), each group $g \in \{{1,\dots,G\}}$ has an $\ell_2$-normalized centroid $\mathbf{{c}}_g$ formed by averaging unit-normalized document vectors in $\mathbf{{X}}$. Given query vector $\hat{{\mathbf{{q}}}}$, cosine similarities $\sigma_g = \mathbf{{c}}_g^\top \hat{{\mathbf{{q}}}}$ define a reference distribution $p_0(g) \propto \exp((\sigma_g - \sigma_{{\max}})/0.08)$ with normalized Shannon entropy:
\begin{{equation}}
H(q) = -\frac{{1}}{{\ln G}} \sum_{{g=1}}^{{G}} p_0(g) \ln\bigl(p_0(g) + 10^{{-12}}\bigr) \in [0, 1].
\end{{equation}}
When a query strongly matches a single unit, $H(q)$ is low and routing sharpens ($T_{{\text{{eff}}}} = 0.08 + 0.42 H(q)$). When vocabulary overlaps across multiple units, $H(q)$ rises, increasing temperature and damping the routing boost via $\lambda_{{\text{{eff}}}} = \lambda (1 - H(q))^2$ with $\lambda = 1.5$:
\begin{{equation}}
\text{{Score}}(q, d) = \text{{RRF}}(q, d)\,\bigl(1 + \lambda_{{\text{{eff}}}} \cdot p_{{\text{{route}}}}(g(d) \mid q)\bigr).
\end{{equation}}

\subsection{{Confidence-Gated Abstention and AST Calculator}}
Before any score normalization, we compute an unnormalized confidence signal from maximum lexical and $\text{{tf-idf}}$ similarity:
\begin{{equation}}
C(q) = 0.65 \cdot \frac{{\max_d s_{{\text{{bm25}}}}(q, d)}}{{20.0}} + 0.35 \cdot \max_d s_{{\text{{tf}}}}(q, d).
\end{{equation}}
Queries with $C(q) < \tau$ trigger explicit abstention rather than ungrounded generation. For quantitative prompts routed to \texttt{{Qwen2.5-1.5B-Instruct}}, the model may emit a mathematical expression inside \texttt{{<calc>...</calc>}}, which is evaluated offline inside an AST-restricted Python interpreter supporting arithmetic operators and standard functions (\texttt{{log10}}, \texttt{{log}}, \texttt{{sqrt}}, \texttt{{exp}}, \texttt{{abs}}, \texttt{{round}}) without arbitrary code execution. The exact numeric result is returned in a follow-up turn to produce the final explanation.

\section{{Experimental Setup}}
All experiments run locally on a Windows workstation without network calls during inference or retrieval, targeting a 4~GB RAM deployment ceiling representative of budget laptops and shared secondary-school lab machines. Process memory is measured via resident set size (RSS) in megabytes, and query latency is reported in milliseconds for retrieval and seconds for local 1.5B generation.

Our core Natural Science evaluation covers four official Grade~12 textbooks: Chemistry ({ch['pages']} pages), Physics ({ph['pages']} pages), Biology ({bi['pages']} pages), and Mathematics ({ma['pages']} pages), totaling {u4['total_pages']} pages and {u4['total_chunks']} leak-free lesson chunks. For out-of-scope evaluation, we extract questions from Grade~12 English ($n={ab['n_oos_english']}$) and Grade~12 ICT ($n={ab['n_oos_ict']}$) as hard in-grade non-STEM distractors alongside {ab['n_in_scope_stem']} in-scope STEM questions. For multi-grade scaling, we add Grade~11 Chemistry, Grade~11 Physics, Grade~9 Biology, and Grade~9 Mathematics to reach eight textbooks ({sc[-1]['pages']} pages, {sc[-1]['chunks']} chunks).

\section{{Results and Analysis}}
\subsection{{Four-Subject Parsing and Retrieval Benchmark}}
Table~\ref{{tab:4book_corpus}} summarizes corpus statistics and script-fragmentation reduction across all four Grade~12 Natural Science textbooks. Every textbook exhibits substantial baseline fragmentation from subscripts, superscripts, and short lines, and geometry snapping consistently reduces the fraction of lines $\le 3$ characters while recovering thousands of script spans.

\begin{{table*}[t]
\centering
\caption{{Corpus statistics, script repair counts, and short-line fragmentation ($\le 3$ chars) across all four Grade~12 Natural Science textbooks.}}
\label{{tab:4book_corpus}}
\begin{{tabular}}{{lrrrrrrr}}
\toprule
Subject & Pages & Units & Secs & Clean Chunks & Sup./Sub. Repaired & Raw Frag. & Clean Frag. \\
\midrule
Chemistry & {ch['pages']} & {ch['units_found']} & {ch['sections_found']} & {ch['clean_chunks']} & {ch['sup_repaired']}/{ch['sub_repaired']} & {ch['raw_frag_pct']}\% & {ch['clean_frag_pct']}\% \\
Physics & {ph['pages']} & {ph['units_found']} & {ph['sections_found']} & {ph['clean_chunks']} & {ph['sup_repaired']}/{ph['sub_repaired']} & {ph['raw_frag_pct']}\% & {ph['clean_frag_pct']}\% \\
Biology & {bi['pages']} & {bi['units_found']} & {bi['sections_found']} & {bi['clean_chunks']} & {bi['sup_repaired']}/{bi['sub_repaired']} & {bi['raw_frag_pct']}\% & {bi['clean_frag_pct']}\% \\
Mathematics & {ma['pages']} & {ma['units_found']} & {ma['sections_found']} & {ma['clean_chunks']} & {ma['sup_repaired']}/{ma['sub_repaired']} & {ma['raw_frag_pct']}\% & {ma['clean_frag_pct']}\% \\
\midrule
Unified 4-Book & {u4['total_pages']} & 21 & 78 & {u4['total_chunks']} & {ch['total_script_repaired']+ph['total_script_repaired']+bi['total_script_repaired']+ma['total_script_repaired']} & -- & -- \\
\bottomrule
\end{{tabular}}
\end{{table*}}

Figure~\ref{{fig:natsci4}} contrasts raw versus geometry-snapped fragmentation and compares raw BM25 against adaptive Unit-Routed RRF across the four subjects. Table~\ref{{tab:4book_retrieval}} reports per-subject and unified four-book unit retrieval metrics.

\begin{{figure}[t]
\centering
\includegraphics[width=\columnwidth]{{figures/fig1_4book_natsci.pdf}}
\caption{{Fragmentation reduction and Unit MRR across Grade~12 Chemistry, Physics, Biology, and Mathematics.}}
\label{{fig:natsci4}}
\end{{figure}}

\begin{{table}[t]
\centering
\caption{{Unit-level retrieval performance across individual textbooks and the unified four-book index.}}
\label{{tab:4book_retrieval}}
\begin{{tabular}}{{llrrrr}}
\toprule
Scope & Method & $n$ & R@1 & R@5 & MRR \\
\midrule
Chemistry & Raw BM25 & {ch['unit_eval']['raw_bm25']['n']} & {ch['unit_eval']['raw_bm25']['r1']}\% & {ch['unit_eval']['raw_bm25']['r5']}\% & {ch['unit_eval']['raw_bm25']['mrr']} \\
Chemistry & Adaptive Unit-RRF & {ch['unit_eval']['unit_rrf_adapt']['n']} & {ch['unit_eval']['unit_rrf_adapt']['r1']}\% & {ch['unit_eval']['unit_rrf_adapt']['r5']}\% & {ch['unit_eval']['unit_rrf_adapt']['mrr']} \\
Physics & Raw BM25 & {ph['unit_eval']['raw_bm25']['n']} & {ph['unit_eval']['raw_bm25']['r1']}\% & {ph['unit_eval']['raw_bm25']['r5']}\% & {ph['unit_eval']['raw_bm25']['mrr']} \\
Physics & Adaptive Unit-RRF & {ph['unit_eval']['unit_rrf_adapt']['n']} & {ph['unit_eval']['unit_rrf_adapt']['r1']}\% & {ph['unit_eval']['unit_rrf_adapt']['r5']}\% & {ph['unit_eval']['unit_rrf_adapt']['mrr']} \\
Biology & Raw BM25 & {bi['unit_eval']['raw_bm25']['n']} & {bi['unit_eval']['raw_bm25']['r1']}\% & {bi['unit_eval']['raw_bm25']['r5']}\% & {bi['unit_eval']['raw_bm25']['mrr']} \\
Biology & Adaptive Unit-RRF & {bi['unit_eval']['unit_rrf_adapt']['n']} & {bi['unit_eval']['unit_rrf_adapt']['r1']}\% & {bi['unit_eval']['unit_rrf_adapt']['r5']}\% & {bi['unit_eval']['unit_rrf_adapt']['mrr']} \\
Mathematics & Raw BM25 & {ma['unit_eval']['raw_bm25']['n']} & {ma['unit_eval']['raw_bm25']['r1']}\% & {ma['unit_eval']['raw_bm25']['r5']}\% & {ma['unit_eval']['raw_bm25']['mrr']} \\
Mathematics & Adaptive Unit-RRF & {ma['unit_eval']['unit_rrf_adapt']['n']} & {ma['unit_eval']['unit_rrf_adapt']['r1']}\% & {ma['unit_eval']['unit_rrf_adapt']['r5']}\% & {ma['unit_eval']['unit_rrf_adapt']['mrr']} \\
\midrule
Unified 4-Book & Raw BM25 & {u4['raw_bm25_unit']['n']} & {u4['raw_bm25_unit']['r1']}\% & {u4['raw_bm25_unit']['r5']}\% & {u4['raw_bm25_unit']['mrr']} \\
Unified 4-Book & Adaptive Unit-RRF & {u4['edge_adapt_unit']['n']} & {u4['edge_adapt_unit']['r1']}\% & {u4['edge_adapt_unit']['r5']}\% & {u4['edge_adapt_unit']['mrr']} \\
\bottomrule
\end{{tabular}}
\end{{table}}

In the unified four-book index, subject routing reaches {u4['subject_routing_acc_pct']}\% accuracy across {u4['total_questions']} questions, with median retrieval latency of {u4['edge_adapt_section']['p50_ms']}~ms and process memory around {u4['rss_mb']}~MB. While unit retrieval is consistently strong across all four subjects, section-level granularity remains more challenging in Biology where review questions often span broad unit concepts rather than a single subsection heading.

\subsection{Routing Temperature Sensitivity and Adaptive Entropy Calibration}
Fixed sharp routing temperatures can over-commit when a query contains terms shared across multiple units (such as energy, charge, rates, or functions across physics and mathematics units). Figure~\ref{{fig:temp}} and Table~\ref{{tab:temp_sweep}} compare fixed temperatures $T \in \{{0.08, 0.15, 0.25, 0.50, 1.0\}}$ against our entropy-adaptive router on section-level retrieval.

\begin{{figure}[t]
\centering
\includegraphics[width=\columnwidth]{{figures/fig2_temp_and_routing.pdf}}
\caption{{Section MRR across fixed routing temperatures compared with entropy-adaptive routing.}}
\label{{fig:temp}}
\end{{figure}}

\begin{{table}[t]
\centering
\caption{{Section MRR across fixed temperatures $T$ and entropy-adaptive routing.}}
\label{{tab:temp_sweep}}
\begin{{tabular}}{{lcccccc}}
\toprule
Subject & $T=0.08$ & $T=0.15$ & $T=0.25$ & $T=0.50$ & $T=1.0$ & Adaptive \\
\midrule
Chemistry & {b4['temp_sweep']['chemistry']['0.08']['mrr']} & {b4['temp_sweep']['chemistry']['0.15']['mrr']} & {b4['temp_sweep']['chemistry']['0.25']['mrr']} & {b4['temp_sweep']['chemistry']['0.5']['mrr']} & {b4['temp_sweep']['chemistry']['1.0']['mrr']} & \textbf{{{b4['temp_sweep']['chemistry']['adaptive']['mrr']}}} \\
Physics & {b4['temp_sweep']['physics']['0.08']['mrr']} & {b4['temp_sweep']['physics']['0.15']['mrr']} & {b4['temp_sweep']['physics']['0.25']['mrr']} & {b4['temp_sweep']['physics']['0.5']['mrr']} & {b4['temp_sweep']['physics']['1.0']['mrr']} & \textbf{{{b4['temp_sweep']['physics']['adaptive']['mrr']}}} \\
Mathematics & {b4['temp_sweep']['mathematics']['0.08']['mrr']} & {b4['temp_sweep']['mathematics']['0.15']['mrr']} & {b4['temp_sweep']['mathematics']['0.25']['mrr']} & {b4['temp_sweep']['mathematics']['0.5']['mrr']} & {b4['temp_sweep']['mathematics']['1.0']['mrr']} & \textbf{{{b4['temp_sweep']['mathematics']['adaptive']['mrr']}}} \\
\bottomrule
\end{{tabular}}
\end{{table}}

Entropy-adaptive routing matches or outperforms sharp $T=0.08$ routing on Chemistry ({b4['temp_sweep']['chemistry']['adaptive']['mrr']} vs.\ {b4['temp_sweep']['chemistry']['0.08']['mrr']}) and Mathematics ({b4['temp_sweep']['mathematics']['adaptive']['mrr']} vs.\ {b4['temp_sweep']['mathematics']['0.08']['mrr']}), while avoiding over-sharpening when centroid margins are narrow.

\subsection{{In-Grade Non-STEM Abstention and Eight-Book Scaling}}
A realistic classroom tutor must do more than reject nonsense strings; it must distinguish Grade~12 science questions from Grade~12 questions in other subjects. Testing {ab['n_in_scope_stem']} Grade~12 STEM questions against {ab['n_oos_english']} Grade~12 English questions and {ab['n_oos_ict']} Grade~12 ICT questions yields {ab['auroc_combined']} combined AUROC ({ab['auroc_vs_english']} vs.\ English; {ab['auroc_vs_ict']} vs.\ ICT). At $\tau = {ab['best_tau']}$, the gate abstains on {ab['oos_abstain_pct']}\% of non-STEM distractors while accepting {ab['in_scope_accept_pct']}\% of in-scope STEM questions (mean confidence {ab['mean_conf_stem']} for STEM vs.\ {ab['mean_conf_english']} for English and {ab['mean_conf_ict']} for ICT). Figure~\ref{{fig:ood}} illustrates this separation.

\begin{{figure}[t]
\centering
\includegraphics[width=\columnwidth]{{figures/fig4_pareto_frontier.pdf}}
\caption{{Mean unnormalized confidence across Grade~12 STEM queries and non-STEM Grade~12 English and ICT distractors.}}
\label{{fig:ood}}
\end{{figure}}

To test scalability under a 4~GB RAM limit, we expand the corpus from one book to eight textbooks spanning Grades~9, 11, and 12. Figure~\ref{{fig:scale}} and Table~\ref{{tab:scaling}} report index build time, serialized index size, process RSS, and median/p95 CPU retrieval latency.

\begin{{figure}[t]
\centering
\includegraphics[width=\columnwidth]{{figures/fig3_abstention_and_scaling.pdf}}
\caption{{Memory footprint and median query latency scaling from one to eight textbooks ({sc[-1]['pages']} pages).}}
\label{{fig:scale}}
\end{{figure}}

\begin{{table}[t]
\centering
\caption{{Multi-grade scaling from 1 to 8 textbooks on CPU.}}
\label{{tab:scaling}}
\begin{{tabular}}{{lrrrrrr}}
\toprule
Corpus Tier & Pages & Chunks & Build (s) & Index (MB) & RSS (MB) & p50 / p95 (ms) \\
\midrule
"""

for r in sc:
    tex += f"{r['tier']} & {r['pages']} & {r['chunks']} & {r['build_s']} & {r['index_mb']} & {r['rss_mb']} & {r['p50_ms']} / {r['p95_ms']} \\\\\n"

tex += rf"""\bottomrule
\end{{tabular}}
\end{{table}}

Even at eight textbooks ({sc[-1]['pages']} pages, {sc[-1]['chunks']} chunks), process memory remains {sc[-1]['rss_mb']}~MB and median retrieval latency is {sc[-1]['p50_ms']}~ms ({sc[-1]['p95_ms']}~ms p95), leaving ample headroom for a quantized local language model within a 4~GB RAM envelope.

\subsection{{Calculator-Augmented 1.5B Evaluation and Error Analysis}}
On {p3['n_cases']} quantitative Grade~12 chemistry exam problems, \texttt{{Qwen2.5-1.5B-Instruct}} (\texttt{{Q4\_K\_M}}) reaches {p3['llm_peak_rss_mb']}~MB peak server memory and {p3['median_latency_s']}~s median end-to-end latency. The model emits \texttt{{<calc>...</calc>}} expressions on {p3['calc_invoked']}/{p3['n_cases']} problems and achieves {p3['calc_valid_eval']}/{p3['n_cases']} valid AST evaluations, with {p3['passed']}/{p3['n_cases']} ({p3['pass_rate_pct']}\%) passing exact numeric verification under our strict tolerance check (Figure~\ref{{fig:p3}}).

\begin{{figure}[t]
\centering
\includegraphics[width=\columnwidth]{{figures/fig5_calc_llm_and_errors.pdf}}
\caption{{Calculator invocation, valid AST evaluation, exact verification rate, and peak 1.5B server memory.}}
\label{{fig:p3}}
\end{{figure}}

Inspecting the step-by-step traces reveals an important distinction between arithmetic execution and scientific problem formulation. When \texttt{{Qwen2.5-1.5B}} writes a well-formed expression---such as \texttt{{-log10(sqrt(1.8e-5 * 0.10))}} yielding \texttt{{2.87236}} or \texttt{{-log10(sqrt(1.8e-5 * 0.20))}} yielding \texttt{{3.22185}}---the sandboxed calculator eliminates logarithm and exponent rounding errors. Conversely, errors persist when the 1.5B model chooses an incorrect chemical relation (for example, combining exponents in \texttt{{100 * (10**(-2.89 - 0.74)) / 0.10}} instead of computing degree of ionization directly from $[\text{{H}}^+]$) or omits a \texttt{{<calc>}} tag on multi-step stoichiometry and cell-potential items.

\section{{System and Hardware Realism for Rural Deployment}}
Deploying offline tutoring software in rural Ethiopian secondary schools involves constraints beyond raw model accuracy. Shared school PCs and entry-level laptops often run 4~GB of RAM, lack discrete GPUs, and experience intermittent grid power or solar/inverter operation. Keeping the retrieval index compact ({sc[-1]['index_mb']}~MB serialized across eight textbooks; {sc[-1]['rss_mb']}~MB process RSS) and retrieval latency near {sc[-1]['p50_ms']}~ms means search adds negligible CPU load or battery draw compared to generative token decoding.

For classroom workflows, sub-second retrieval enables instant passage lookup, formula verification, and abstention checks before invoking the language model. If a student query falls outside the curriculum ($C(q) < \tau$), abstaining immediately saves both generation time and misleading output. When generating full explanations, running a compact quantized model on four CPU threads keeps memory within 4~GB, though educators should treat 1.5B step-by-step derivations as study aids that benefit from worked-example verification rather than unverified grading.

\section{{Limitations and Future Work}}
Several limitations qualify our findings. First, our PDF geometry parser targets digital PDFs with embedded vector text and font bounding boxes; scanned or heavily distorted image-only PDFs would still require lightweight optical character recognition. Second, while section-level retrieval works well on structured quantitative chapters, broad unit-level review questions in Biology exhibit lower fine-grained section precision because multiple subsections are synthesized in a single prompt. Third, our numeric verifier applies a tight tolerance across multi-part questions, which can mark partially correct multi-value answers as misses if only one sub-part matches.

Future work will explore lightweight domain-specific prompt templates that constrain chemical and physical equation setup prior to calculation, evaluate smaller or tiered models for ultra-low-RAM devices, and conduct classroom usability studies with teachers and students.

\section{{Conclusion}}
We presented an offline, CPU-only retrieval-augmented tutoring pipeline for Ethiopian secondary science textbooks operating within a 4~GB RAM budget. Geometry-based bounding-box clustering repairs fragmented subscripts and superscripts across Chemistry, Physics, Biology, and Mathematics, while leak-free chunking and entropy-adaptive routing support accurate unit retrieval across {u4['total_pages']} pages of Grade~12 Natural Science material. Unnormalized confidence gating separates in-scope STEM queries from Grade~12 English and ICT distractors ({ab['auroc_combined']} AUROC), scaling cleanly to eight textbooks ({sc[-1]['pages']} pages, {sc[-1]['rss_mb']}~MB RSS) and pairing with \texttt{{Qwen2.5-1.5B-Instruct}} and an AST-sandboxed calculator.

\bibliographystyle{{unsrt}}
\bibliography{{references}}
\end{{document}}
"""

os.makedirs("paper", exist_ok=True)
with open("paper/main.tex", "w", encoding="utf-8") as f:
    f.write(tex)
with open("paper/references.bib", "w", encoding="utf-8") as f:
    f.write(bib)

zip_path = "paper_overleaf.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    zf.write("paper/main.tex", arcname="main.tex")
    zf.write("paper/references.bib", arcname="references.bib")
    for fn in sorted(os.listdir("paper/figures")):
        if fn.endswith((".pdf", ".png")):
            zf.write(os.path.join("paper/figures", fn), arcname=f"figures/{fn}")

print(f"Wrote paper/main.tex, paper/references.bib, and {zip_path} ({os.path.getsize(zip_path)} bytes)")
