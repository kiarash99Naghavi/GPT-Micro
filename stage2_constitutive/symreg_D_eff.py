"""Case 3 - constitutive model for the effective diffusivity D_eff (Eq. 8).

GPT-Micro Stage 2: uses the discovered state-microstructure models (Eqs. 6-7) plus
the mass-conservation law (Eq. 4) to generate a synthetic (D_eff, S) dataset, then
runs PySR to discover the analytical constitutive model D_eff(R, T, theta0, t).

    python stage2_constitutive/symreg_D_eff.py

Requires ``R_with_x1_x2_x3.xlsx`` (neck-geometry coefficients) next to this file.
PySR needs a working Julia install (installed automatically on first run).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import RESULTS_DIR  # noqa: E402
from gptmicro import physics, symreg  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent
OUT_DIR = RESULTS_DIR / "D_eff"
TARGET = "D_eff (nm^2/s)"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Generate synthetic P-S data by integrating the conservation laws (Fig. 3j-k).
    print("Generating synthetic D_eff dataset...")
    x_values = physics.load_x_values(DATA_DIR / "R_with_x1_x2_x3.xlsx")
    dataset = physics.generate_synthetic_dataset(x_values)
    dataset.to_excel(OUT_DIR / "combined_D_eff_results.xlsx", index=False)
    print(f"Synthetic dataset: {len(dataset)} rows")

    # 2. Experiment-wise train/validation/test split.
    print("\nSplitting by experiment...")
    train, val, test = symreg.split_by_experiments(dataset, target_col=TARGET)

    # 3. Symbolic regression for the constitutive model (Fig. 3l-m).
    print("\nRunning symbolic regression...")
    result = symreg.run_symbolic_regression(train, val, test, target_col=TARGET)

    symreg.save_results(result, "D_eff", OUT_DIR / "symbolic_regression_results_D_eff.txt")
    print("\nDiscovered D_eff constitutive model:")
    print(f"  y_norm = {result['equation_normalized']}")


if __name__ == "__main__":
    main()
