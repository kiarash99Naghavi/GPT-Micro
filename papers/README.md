# Legacy paper corpus (RAG knowledge source)

The PDF corpus is intentionally **left empty** in this repository. The full set of
legacy scientific papers used for autonomous knowledge extraction is **provided on
request**.

## What goes here

Place the legacy `*.pdf` files directly in this folder. On the first Stage 1 run
they are parsed once with LlamaParse and cached to `parsed_corpus.pkl`, then
embedded and indexed for Retrieval-Augmented Generation (RAG), exactly as in
Fig. 4 of the paper.

For the nanowire-sintering testbed, the corpus consisted of **~48 legacy papers on
sintering of metal nanoparticles and nanowires**. Per the paper (Section 3.2),
recent work on inter-nanowire *rotation* was deliberately **excluded** from the
corpus to demonstrate that GPT-Micro can fill missing physics via data-driven
hypothesis refinement.

## Key references defining the method and testbed

These are the papers that define the problem and the constitutive-law formulation;
the full corpus and citation list are supplied with the datasets on request.

- Symbolic regression engine: **PySR** — M. Cranmer, *Interpretable Machine
  Learning for Science with PySR and SymbolicRegression.jl*, arXiv:2305.01582.
- Nanowire sintering process testbed (experimental inception, 2009) and the
  human-driven constitutive model (2021) that GPT-Micro is benchmarked against —
  see references [61], [62] of the GPT-Micro paper.
- MD simulation of inter-nanowire rotation and shrinkage during sintering — see
  references [59], [60] of the GPT-Micro paper.

> The complete annotated bibliography (all ~48 corpus PDFs plus the 62 in-text
> references) is delivered together with the datasets.
