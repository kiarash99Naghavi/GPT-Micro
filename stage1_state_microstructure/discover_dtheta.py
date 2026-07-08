"""Case 1 - state-microstructure model for the rotation rate dtheta (Eq. 7).

Discovers dtheta = h_2(R, T, theta_0, t) via LLM hypothesis generation + refinement
(GPT-Micro Stage 1). Run as a script after exporting the API keys and placing the
train/validation/test CSVs next to this file (columns: R, T, theta_0, t, dtheta).

    python stage1_state_microstructure/discover_dtheta.py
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
OUT_DIR = RESULTS_DIR / "dtheta"

RETRIEVAL_PROMPT = """
Only use knowledge from PDFs. Retrieve and analyze direct relationships between
radius (R), sintering temperature (T), initial rotational angle (theta_0), sintering
time (t) and the rate of change of rotational angle (dtheta) of nanowires or
nanoparticles as observed in academic papers. Identify how each of these variables
(R, T, theta_0, t) influences the rate of change of rotational angle (dtheta).
Specifically, examine whether the relationship is positive, negative, logarithmic,
polynomial, or exponential. Provide concrete data or text describing the behavior of
dtheta in response to changes in R, T, theta_0, and t, and explain the process and
variables.
"""

QUESTIONS_PROMPT = """
Answer these four questions based ONLY on the retrieved information:
1. Influence of radius (R) on dtheta?
2. Influence of sintering temperature (T) on dtheta?
3. Influence of initial rotational angle (theta_0) on dtheta?
4. Influence of sintering time (t) on dtheta?
For each: state whether the relationship is positive, negative, logarithmic,
polynomial, or exponential, and give the supporting evidence.
"""

GENERATION_PROMPT = """Use the following retrieved information:
{retrieved}

Based on the retrieved relationships between radius (R), sintering temperature (T),
initial rotational angle (theta_0) and sintering time (t), affecting the rate of change
of rotational angle (dtheta) of nanowires, generate a Python function for h_2 used in:

    dtheta = h_2(R, T, theta_0, t)

The function can be linear, exponential, logarithmic, or trigonometric. Format it as:

def model(X, a0, ...):
    R, T, theta_0, t = X
    h_2 = ...
    return h_2

Provide no other context or explanation - just the Python function. Only use the
retrieved information to generate the equation."""

SPEC = StateMicrostructureSpec(
    target="dtheta",
    func_name="h_2",
    feature_cols=["R", "T", "theta_0", "t"],
    retrieval_prompt=RETRIEVAL_PROMPT,
    questions_prompt=QUESTIONS_PROMPT,
    generation_prompt=GENERATION_PROMPT,
    refinement_intro="the rate of change of rotational angle (dtheta) of nanowires as a "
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

    # Phase 1: 50 initial hypotheses.
    results, summary = hypothesis.generate_initial_hypotheses(SPEC, retrieve_fn, train, val)
    _write("top20_models_summary.txt", summary)

    test_summary, _ = hypothesis.evaluate_on(SPEC, results, test, label="test")
    _write("test_set_results.txt", test_summary)

    # Phase 2: refine until validation R^2 crosses the threshold.
    results, summary, _ = hypothesis.refine_until_threshold(
        SPEC, retrieve_fn, train, val, summary, results)
    _write("Refinement_summary_P3_results.txt", summary)

    p3_summary, p3_scores = hypothesis.evaluate_on(SPEC, results, test, label="test")
    _write("phase3_test_results.txt", p3_summary)

    ex_summary, ex_scores = hypothesis.evaluate_on(SPEC, results, extrap, label="extrapolation")
    _write("phase3_test_extrapolation_results.txt", ex_summary)

    plotting.plot_metric_bars(
        {"test": {"mse": [s["mse"] for s in p3_scores], "r2": [s["r2"] for s in p3_scores]}},
        title="dtheta model - test performance across hypotheses",
        save_path=str(OUT_DIR / "dtheta_test_metrics.png"), show=False)

    print("\nBest discovered dtheta model:\n", results[0]["model_code"])


if __name__ == "__main__":
    main()
