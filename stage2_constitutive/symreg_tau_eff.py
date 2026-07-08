"""Case 4 - constitutive model for the effective rotational torque Gamma_eff / tau_eff (Eq. 9).

GPT-Micro Stage 2: uses the discovered state-microstructure models (Eqs. 6-7) plus
the angular-momentum-conservation law (Eq. 5) to generate a synthetic (tau_eff, S)
dataset, then runs PySR to discover the analytical constitutive model
Gamma_eff(R, T, theta0, t).

    python stage2_constitutive/symreg_tau_eff.py

Requires ``R_with_x1_x2_x3.xlsx`` (neck-geometry coefficients) next to this file.
Shares the exact synthetic-data and symbolic-regression machinery of the D_eff case;
only the target property (and hence conservation law, Eq. 5) differs.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import RESULTS_DIR  # noqa: E402
from gptmicro import physics, symreg  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent
OUT_DIR = RESULTS_DIR / "tau_eff"
TARGET = "tau_eff (kg/s)"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Generating synthetic tau_eff dataset...")
    x_values = physics.load_x_values(DATA_DIR / "R_with_x1_x2_x3.xlsx")
    dataset = physics.generate_synthetic_dataset(x_values)
    dataset.to_excel(OUT_DIR / "combined_tau_eff_results.xlsx", index=False)
    print(f"Synthetic dataset: {len(dataset)} rows")

    print("\nSplitting by experiment...")
    train, val, test = symreg.split_by_experiments(dataset, target_col=TARGET)

    print("\nRunning symbolic regression...")
    result = symreg.run_symbolic_regression(train, val, test, target_col=TARGET)

    symreg.save_results(result, "tau_eff", OUT_DIR / "symbolic_regression_results_tau_eff.txt")
    print("\nDiscovered tau_eff constitutive model:")
    print(f"  y_norm = {result['equation_normalized']}")


if __name__ == "__main__":
    main()
