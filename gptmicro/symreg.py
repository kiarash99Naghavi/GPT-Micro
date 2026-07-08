"""Symbolic regression of the constitutive model P(S) with PySR.

The synthetic (P, S) dataset produced by :mod:`gptmicro.physics` is split by
*experiment* (unique R, T, theta0 combination) so that whole trajectories stay
together, the target property is standardised, and PySR searches for a compact
analytical expression (Eqs. 8-9). The same routine serves both D_eff and tau_eff;
only the target column and output filenames differ.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

FEATURE_COLS = ["R_nm", "T_K", "theta0_deg", "Time_ps"]
EXPERIMENT_COLS = ["R_nm", "T_K", "theta0_deg"]


# --------------------------------------------------------------------------- #
# Experiment-wise train / validation / test split (60 / 20 / 20)
# --------------------------------------------------------------------------- #
def split_by_experiments(df, target_col, test_ratio=0.2, val_ratio=0.2, random_seed=42):
    """Split whole experiments (not individual time points) into train/val/test."""
    experiments = df[EXPERIMENT_COLS].drop_duplicates()
    experiments = experiments.sample(frac=1, random_state=random_seed).reset_index(drop=True)

    n = len(experiments)
    n_test = int(n * test_ratio)
    n_val = int(n * val_ratio)

    test_exp = experiments.iloc[:n_test]
    val_exp = experiments.iloc[n_test:n_test + n_val]
    train_exp = experiments.iloc[n_test + n_val:]

    def rows_for(exp):
        return pd.merge(exp, df, on=EXPERIMENT_COLS, how="left")

    train, val, test = rows_for(train_exp), rows_for(val_exp), rows_for(test_exp)
    for name, part in (("train", train), ("validation", val), ("test", test)):
        part.dropna(subset=[target_col], inplace=True)
        print(f"  {name}: {part[EXPERIMENT_COLS].drop_duplicates().shape[0]} experiments, "
              f"{len(part)} points")
    return train, val, test


def _clean_equation(eq_str):
    """Rewrite PySR's placeholder feature names (x0..x3) back to physical symbols."""
    for placeholder, name in zip(("x0", "x1", "x2", "x3"), ("R", "T", "theta0", "t")):
        eq_str = eq_str.replace(placeholder, name)
    return eq_str.replace("θ", "theta")


def build_regressor(random_state=42):
    """Instantiate a PySR regressor with the paper's operator set and settings."""
    import pysr

    return pysr.PySRRegressor(
        niterations=200,
        population_size=50,
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["exp", "log", "sqrt", "sin", "cos", "abs"],
        maxsize=25,
        constraints={"^": (4, 2)},
        tournament_selection_n=10,
        tournament_selection_p=0.86,
        adaptive_parsimony_scaling=10,
        parsimony=0.003,
        loss="loss(x, y) = abs(x - y)",
        verbosity=1,
        progress=True,
        random_state=random_state,
    )


def run_symbolic_regression(train_df, val_df, test_df, target_col,
                            normalize_target=True):
    """Fit PySR on standardised targets and score on all three splits.

    Returns a dict with the discovered equations (normalised and original scale)
    and the MSE / R^2 metrics per split.
    """
    X_train = train_df[FEATURE_COLS].values
    X_val = val_df[FEATURE_COLS].values
    X_test = test_df[FEATURE_COLS].values
    y_train = train_df[target_col].values
    y_val = val_df[target_col].values
    y_test = test_df[target_col].values

    scaler = None
    y_train_fit, y_val_fit, y_test_fit = y_train, y_val, y_test
    if normalize_target:
        scaler = StandardScaler()
        y_train_fit = scaler.fit_transform(y_train.reshape(-1, 1)).flatten()
        y_val_fit = scaler.transform(y_val.reshape(-1, 1)).flatten()
        y_test_fit = scaler.transform(y_test.reshape(-1, 1)).flatten()

    model = build_regressor()
    model.fit(X_train, y_train_fit)

    try:
        best_eq = _clean_equation(str(model.sympy()))
    except Exception:  # noqa: BLE001
        best_eq = _clean_equation(str(model.equations_.iloc[0])) if len(model.equations_) else "n/a"

    def scored(X, y_fit):
        pred = model.predict(X)
        return {"mse": mean_squared_error(y_fit, pred), "r2": r2_score(y_fit, pred), "pred": pred}

    metrics_norm = {k: scored(X, y) for k, (X, y) in {
        "train": (X_train, y_train_fit),
        "val": (X_val, y_val_fit),
        "test": (X_test, y_test_fit),
    }.items()}

    best_eq_original = None
    metrics_orig = None
    if scaler is not None:
        mean, scale = scaler.mean_[0], scaler.scale_[0]
        best_eq_original = f"{mean:.6e} + {scale:.6e} * ({best_eq})"
        metrics_orig = {}
        for split, y_true in (("train", y_train), ("val", y_val), ("test", y_test)):
            pred_orig = scaler.inverse_transform(
                metrics_norm[split]["pred"].reshape(-1, 1)).flatten()
            metrics_orig[split] = {"mse": mean_squared_error(y_true, pred_orig),
                                   "r2": r2_score(y_true, pred_orig)}

    return {
        "model": model,
        "equation_normalized": best_eq,
        "equation_original": best_eq_original,
        "metrics_normalized": {k: {"mse": v["mse"], "r2": v["r2"]}
                               for k, v in metrics_norm.items()},
        "metrics_original": metrics_orig,
    }


def save_results(result, target_name, filename):
    """Write the discovered equation and metrics to a text report."""
    with open(filename, "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write(f"SYMBOLIC REGRESSION RESULTS FOR {target_name}\n")
        f.write("=" * 70 + "\n\n")
        f.write("EQUATION (normalized target):\n")
        f.write(f"  y_norm(R, T, theta0, t) = {result['equation_normalized']}\n\n")
        if result["equation_original"]:
            f.write("EQUATION (original scale):\n")
            f.write(f"  {target_name}(R, T, theta0, t) = {result['equation_original']}\n\n")
        f.write("PERFORMANCE (normalized scale):\n")
        for split, m in result["metrics_normalized"].items():
            f.write(f"  {split}: MSE={m['mse']:.6f}  R2={m['r2']:.6f}\n")
        if result["metrics_original"]:
            f.write("\nPERFORMANCE (original scale):\n")
            for split, m in result["metrics_original"].items():
                f.write(f"  {split}: MSE={m['mse']:.3e}  R2={m['r2']:.6f}\n")
    print(f"Saved results: {filename}")
