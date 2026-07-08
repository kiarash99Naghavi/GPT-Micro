"""LLM-driven hypothesis generation, calibration and refinement.

This module discovers the *state-microstructure model* M: it prompts the LLM to
propose analytical hypotheses mu = L(S) for a microstructure attribute (dtheta or
ddelta), calibrates each hypothesis' coefficients on the small high-fidelity
training set with non-linear least squares, ranks them by validation error, and
iteratively refines the best ones until the validation R^2 crosses the threshold.

The two case studies (dtheta, ddelta) differ only in the target variable, the
generated function name, and the prompt wording, all captured by
:class:`StateMicrostructureSpec`. The search logic below is shared verbatim.
"""

from __future__ import annotations

import inspect
import random
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import openai
from scipy.optimize import curve_fit
from sklearn.metrics import mean_squared_error, r2_score

from config import (
    CURVE_FIT_MAXFEV,
    LLM_MODEL,
    N_INITIAL_HYPOTHESES,
    N_REFINED_HYPOTHESES,
    N_TOP_HYPOTHESES,
    R2_THRESHOLD,
    require_openai_key,
)


@dataclass
class StateMicrostructureSpec:
    """Everything that distinguishes one state-microstructure case from another."""

    target: str                       # target microstructure attribute column, e.g. "dtheta"
    func_name: str                    # function symbol the LLM must return, e.g. "h_2"
    feature_cols: list = field(default_factory=lambda: ["R", "T", "theta_0", "t"])
    retrieval_prompt: str = ""        # knowledge-extraction prompt (Table 1)
    questions_prompt: str = ""        # QA confirmation prompt
    generation_prompt: str = ""       # initial hypothesis prompt (Table 2)
    refinement_intro: str = ""        # target description used in the refinement prompt (Table 3)


# --------------------------------------------------------------------------- #
# LLM calls
# --------------------------------------------------------------------------- #
def _strip_code_fence(code: str) -> str:
    return code.replace("```python", "").replace("```", "")


def generate_hypothesis(spec: StateMicrostructureSpec, retrieved_information: str) -> str:
    """Ask the LLM for one initial hypothesis ``def model(X, a0, ...)`` (Fig. 5c)."""
    require_openai_key()
    client = openai.OpenAI()
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": "Generates Python code."},
            {"role": "user", "content": spec.generation_prompt.format(
                retrieved=retrieved_information)},
        ],
        max_tokens=350,
        temperature=random.uniform(0.7, 1.2),
    )
    return _strip_code_fence(response.choices[0].message.content)


def _refinement_prompt(spec: StateMicrostructureSpec, retrieved: str, summary: str) -> str:
    return f"""
    Use the following retrieved information:
    {retrieved}

    The results for the top {N_TOP_HYPOTHESES} models were as follows:
    {summary}

    The R2 scores indicate how well each model fits the data. An R2 score closer to 1
    means a better fit, while a lower R2 score indicates a weaker fit. Therefore, the
    models with higher R2 scores and lower MSE are more reliable and should be given
    more consideration when creating new models.

    Based on this information, please generate an improved, complete function which leads
    to better R2 scores for modeling {spec.refinement_intro}.

    The model should be generated in this format:

    def improved_model(X, a0, ...):
        {', '.join(spec.feature_cols)} = X
        {spec.func_name} = ...
        return {spec.func_name}

    Your task is to alter the equations based on previously retrieved information and
    previous best equations by combining or modifying operations (e.g., changing
    divisions to multiplications, combining terms, or introducing new terms) between
    {', '.join(spec.feature_cols)} and {spec.target} that you retrieve from the provided
    information.

    The function must always conclude with return {spec.func_name}. Return only complete
    Python code, with all equations fully defined. Do not add comments.
    """


def refine_hypothesis(spec: StateMicrostructureSpec, retrieved: str, summary: str) -> str:
    """Ask the LLM for one refined hypothesis ``def improved_model(...)`` (Fig. 5l)."""
    require_openai_key()
    client = openai.OpenAI()
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": "Generates Python code. The function must "
             f"always conclude with return {spec.func_name}."},
            {"role": "user", "content": _refinement_prompt(spec, retrieved, summary)},
        ],
        max_tokens=300,
    )
    return _strip_code_fence(response.choices[0].message.content)


# --------------------------------------------------------------------------- #
# Calibration & scoring 
# --------------------------------------------------------------------------- #
def _compile_model(model_code: str, entrypoint: str) -> Callable:
    """Execute LLM-generated code and return the requested callable."""
    namespace: dict = {"np": np}
    exec(model_code, namespace)
    return namespace[entrypoint]


def _features(df, spec: StateMicrostructureSpec):
    return tuple(df[col].values for col in spec.feature_cols)


def calibrate_and_score(model_fn, spec, train_df, val_df):
    """Fit coefficients on the training set and score on train + validation sets."""
    X_train, y_train = _features(train_df, spec), train_df[spec.target].values
    X_val, y_val = _features(val_df, spec), val_df[spec.target].values

    num_params = len(inspect.signature(model_fn).parameters) - 1
    popt, _ = curve_fit(
        model_fn, X_train, y_train,
        p0=[1.0] * num_params, maxfev=CURVE_FIT_MAXFEV,
    )
    train_pred, val_pred = model_fn(X_train, *popt), model_fn(X_val, *popt)
    return {
        "optimized_parameters": popt.tolist(),
        "train_mse": mean_squared_error(y_train, train_pred),
        "train_r2": r2_score(y_train, train_pred),
        "validation_mse": mean_squared_error(y_val, val_pred),
        "validation_r2": r2_score(y_val, val_pred),
    }


def _format_summary(results, header) -> str:
    summary = f"\n{header}\n"
    for i, r in enumerate(results):
        summary += (
            f"Rank {i + 1}:\n"
            f"Model Code:\n{r['model_code']}\n"
            f"Optimized Parameters: {r['optimized_parameters']}\n"
            f"Train R2 - {r['target']}: {r['train_r2']:.4f}\n"
            f"Train MSE - {r['target']}: {r['train_mse']:.6e}\n"
            f"Validation R2 - {r['target']}: {r['validation_r2']:.4f}\n"
            f"Validation MSE - {r['target']}: {r['validation_mse']:.6e}\n\n"
        )
    return summary


# --------------------------------------------------------------------------- #
# Phase 1: initial hypothesis generation 
# --------------------------------------------------------------------------- #
def generate_initial_hypotheses(spec, retrieve_fn, train_df, val_df,
                                n_hypotheses=N_INITIAL_HYPOTHESES):
    """Generate, calibrate and rank the initial set of hypotheses.

    ``retrieve_fn`` is a zero-argument callable returning the 'retrieved
    information' string (so RAG can be re-queried per iteration, as in the paper).
    """
    results = []
    iteration = 0
    while iteration < n_hypotheses:
        try:
            model_code = generate_hypothesis(spec, retrieve_fn())
            model_fn = _compile_model(model_code, "model")
            scores = calibrate_and_score(model_fn, spec, train_df, val_df)
            results.append({"model_code": model_code, "entrypoint": "model",
                            "target": spec.target, **scores})
            iteration += 1
            print(f"[phase 1] hypothesis {iteration}/{n_hypotheses} "
                  f"val R2={scores['validation_r2']:.4f}")
        except Exception as exc:  # noqa: BLE001
            print(f"[phase 1] hypothesis failed: {exc}")
    results.sort(key=lambda r: r["validation_mse"])
    top = results[:N_TOP_HYPOTHESES]
    return top, _format_summary(top, f"Top {N_TOP_HYPOTHESES} initial hypotheses "
                                     f"({spec.target}):")


# --------------------------------------------------------------------------- #
# Phase 2: hypothesis refinement
# --------------------------------------------------------------------------- #
def refine_hypotheses_once(spec, retrieve_fn, train_df, val_df, summary, results,
                           n_hypotheses=N_REFINED_HYPOTHESES):
    """One refinement round: generate, calibrate and re-rank refined hypotheses."""
    iteration = 0
    while iteration < n_hypotheses:
        try:
            code = refine_hypothesis(spec, retrieve_fn(), summary)
            model_fn = _compile_model(code, "improved_model")
            scores = calibrate_and_score(model_fn, spec, train_df, val_df)
            results.append({"model_code": code, "entrypoint": "improved_model",
                            "target": spec.target, **scores})
            iteration += 1
            print(f"[phase 2] refined {iteration}/{n_hypotheses} "
                  f"val R2={scores['validation_r2']:.4f}")
        except Exception as exc:  # noqa: BLE001
            print(f"[phase 2] refinement failed: {exc}")
    results.sort(key=lambda r: r["validation_mse"])
    top = results[:N_TOP_HYPOTHESES]
    return top, _format_summary(top, f"Top {N_TOP_HYPOTHESES} refined hypotheses "
                                     f"({spec.target}):")


def refine_until_threshold(spec, retrieve_fn, train_df, val_df, summary, results,
                           r2_threshold=R2_THRESHOLD, max_rounds=3):
    """Repeat refinement until the best validation R^2 crosses the threshold (Fig. 5i)."""
    rounds = 0
    while (1 - results[0]["validation_r2"] > (1 - r2_threshold)) and rounds < max_rounds:
        print(f"[phase 2] round {rounds + 1}: best val R2={results[0]['validation_r2']:.4f} "
              f"(target > {r2_threshold})")
        summary, results = refine_hypotheses_once(
            spec, retrieve_fn, train_df, val_df, summary, results)
        rounds += 1
    return results, summary, rounds


# --------------------------------------------------------------------------- #
# Testing 
# --------------------------------------------------------------------------- #
def evaluate_on(spec, results, test_df, label="test"):
    """Score the top hypotheses on an unseen test / extrapolation set."""
    X_test, y_test = _features(test_df, spec), test_df[spec.target].values
    summary = f"\nTop {min(N_TOP_HYPOTHESES, len(results))} model {label} results ({spec.target}):\n"
    scored = []
    for i, r in enumerate(results[:N_TOP_HYPOTHESES]):
        model_fn = _compile_model(r["model_code"], r["entrypoint"])
        pred = model_fn(X_test, *r["optimized_parameters"])
        mse, r2 = mean_squared_error(y_test, pred), r2_score(y_test, pred)
        scored.append({"rank": i + 1, "mse": mse, "r2": r2})
        summary += (f"RANK {i + 1}:\nModel Code:\n{r['model_code']}\n"
                    f"Optimized Parameters: {r['optimized_parameters']}\n"
                    f"Test MSE - {spec.target}: {mse:.6e}\n"
                    f"Test R2 - {spec.target}: {r2:.6f}\n" + "-" * 60 + "\n\n")
    return summary, scored
