"""Case 2 - state-microstructure model for the shrinkage rate ddelta (Eq. 6).

Discovers ddelta = h_1(R, T, theta_0, t) via LLM hypothesis generation + refinement
(GPT-Micro Stage 1). Identical search machinery to the dtheta case; only the target
variable, the generated function name (h_1) and the prompt wording differ.

    python stage1_state_microstructure/discover_ddelta.py

Data CSVs (columns: R, T, theta_0, t, ddelta) must sit next to this file.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import RESULTS_DIR  # noqa: E402
from gptmicro import hypothesis, plotting, rag  # noqa: E402
from gptmicro.hypothesis import StateMicrostructureSpec  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent
OUT_DIR = RESULTS_DIR / "ddelta"

RETRIEVAL_PROMPT = """
Only use knowledge from PDFs. Retrieve and analyze direct relationships between
radius (R), sintering temperature (T), initial rotational angle (theta_0), sintering
time (t) and the rate of change of shrinkage (ddelta) of nanowires or nanoparticles as
observed in academic papers. Identify how each of these variables influences ddelta.
Specifically, examine whether the relationship is positive, negative, logarithmic,
polynomial, or exponential, and provide concrete supporting evidence and the process
description.
"""

QUESTIONS_PROMPT = """
Answer these four questions based ONLY on the retrieved information:
1. Influence of radius (R) on ddelta?
2. Influence of sintering temperature (T) on ddelta?
3. Influence of initial rotational angle (theta_0) on ddelta?
4. Influence of sintering time (t) on ddelta?
For each: state whether the relationship is positive, negative, logarithmic,
polynomial, or exponential, and give the supporting evidence.
"""

GENERATION_PROMPT = """Use the following retrieved information:
{retrieved}

Based on the retrieved relationships between radius (R), sintering temperature (T),
initial rotational angle (theta_0) and sintering time (t), affecting the rate of change
of shrinkage (ddelta) of nanowires, generate a Python function for h_1 used in:

    ddelta = h_1(R, T, theta_0, t)

The function can be linear, exponential, logarithmic, or trigonometric. Format it as:

def model(X, a0, ...):
    R, T, theta_0, t = X
    h_1 = ...
    return h_1

Provide no other context or explanation - just the Python function. Only use the
retrieved information to generate the equation."""

SPEC = StateMicrostructureSpec(
    target="ddelta",
    func_name="h_1",
    feature_cols=["R", "T", "theta_0", "t"],
    retrieval_prompt=RETRIEVAL_PROMPT,
    questions_prompt=QUESTIONS_PROMPT,
    generation_prompt=GENERATION_PROMPT,
    refinement_intro="the rate of change of shrinkage (ddelta) of nanowires as a "
                     "function of radius (R), sintering temperature (T), initial "
                     "rotational angle (theta_0) and sintering time (t)",
)


def _write(name, text):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / name).write_text(text, encoding="utf-8")
    print(f"Saved: {OUT_DIR / name}")


def main():
    train = pd.read_csv(DATA_DIR / "training.csv")
    val = pd.read_csv(DATA_DIR / "validation.csv")
    test = pd.read_csv(DATA_DIR / "testing.csv")
    extrap = pd.read_csv(DATA_DIR / "testing_extrapolation.csv")

    documents = rag.load_or_parse_corpus(os.environ.get("GPTMICRO_PDF_DIR", "papers"))
    query_engine = rag.build_query_engine(documents)

    def retrieve_fn():
        return rag.retrieve(query_engine, SPEC.retrieval_prompt)

    results, summary = hypothesis.generate_initial_hypotheses(SPEC, retrieve_fn, train, val)
    _write("top20_models_summary.txt", summary)

    test_summary, _ = hypothesis.evaluate_on(SPEC, results, test, label="test")
    _write("test_set_results.txt", test_summary)

    results, summary, _ = hypothesis.refine_until_threshold(
        SPEC, retrieve_fn, train, val, summary, results)
    _write("Refinement_summary_P3_results.txt", summary)

    p3_summary, p3_scores = hypothesis.evaluate_on(SPEC, results, test, label="test")
    _write("improved_model_results.txt", p3_summary)

    ex_summary, _ = hypothesis.evaluate_on(SPEC, results, extrap, label="extrapolation")
    _write("testing_extrapolation_set_results.txt", ex_summary)

    plotting.plot_metric_bars(
        {"test": {"mse": [s["mse"] for s in p3_scores], "r2": [s["r2"] for s in p3_scores]}},
        title="ddelta model - test performance across hypotheses",
        save_path=str(OUT_DIR / "ddelta_test_metrics.png"), show=False)

    print("\nBest discovered ddelta model:\n", results[0]["model_code"])


if __name__ == "__main__":
    main()
