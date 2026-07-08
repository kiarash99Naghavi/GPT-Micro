"""Conservation-law forward model for synthetic P-S data generation (Eqs. 4-5).

Given the discovered state-microstructure models for the shrinkage rate
``ddelta`` (Eq. 6) and the rotation rate ``dtheta`` (Eq. 7), this module integrates
the neck geometry forward in time and back-solves the conservation laws for the
material properties D_eff (Eq. 4) and Gamma_eff / tau_eff (Eq. 5). The resulting
(P, S) pairs are the synthetic dataset fed to symbolic regression (Fig. 3j-k).

The coefficients of ``calculate_ddelta`` / ``calculate_dtheta`` are the
material-specific coefficients discovered in the paper (Supplementary S4).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import (
    ANGLE_VALUES,
    DELTA0_INITIAL,
    ETA_C,
    GAMMA_S,
    K_BOLTZMANN,
    OMEGA,
    PHI,
    RADIUS_VALUES,
    TEMPERATURE_VALUES,
    TIME_STEPS,
)


# --------------------------------------------------------------------------- #
# Neck-geometry lookup: x1, x2, x3 are R-dependent shape coefficients used in the
# projected-area/perimeter (a, b, P) geometry. They come from R_with_x1_x2_x3.xlsx.
# --------------------------------------------------------------------------- #
def load_x_values(filename="R_with_x1_x2_x3.xlsx"):
    """Load the R -> (x1, x2, x3) shape-coefficient table."""
    return pd.read_excel(filename)


def get_x_values_for_R(x_values_df, R):
    """Return (x1, x2, x3) for a radius R by table lookup / linear interpolation."""
    sorted_df = x_values_df.sort_values("R")
    if R in sorted_df["R"].values:
        row = sorted_df[sorted_df["R"] == R].iloc[0]
        return row["x1"], row["x2"], row["x3"]
    if R < sorted_df["R"].min():
        row = sorted_df.iloc[0]
        return row["x1"], row["x2"], row["x3"]
    if R > sorted_df["R"].max():
        row = sorted_df.iloc[-1]
        return row["x1"], row["x2"], row["x3"]
    return (
        np.interp(R, sorted_df["R"], sorted_df["x1"]),
        np.interp(R, sorted_df["R"], sorted_df["x2"]),
        np.interp(R, sorted_df["R"], sorted_df["x3"]),
    )


# --------------------------------------------------------------------------- #
# Discovered state-microstructure models (Eqs. 6-7, coefficients from Supp. S4)
# --------------------------------------------------------------------------- #
def calculate_ddelta(R, T, theta0, t):
    """Shrinkage rate ddelta = a0 (1/R)^a1 T^a2 / (1 + a3 theta0) * t^a3  (Eq. 6)."""
    a0 = 7.866936228485113e-21
    a1 = 6.483408523479145
    a2 = 8.389993556883502
    a3 = 5.2815252601512564e-5
    return a0 * ((1 / R) ** a1) * (T ** a2) * (1 / (1 + (a3 * theta0))) * (t ** a3)


def calculate_dtheta(R, T, theta0, t):
    """Rotation rate dtheta (Eq. 7), returned in degrees/second."""
    a0 = 7.668452600036074e-10
    a1 = 5.492962764160785
    a2 = 3.971378817774457
    a3 = 0.11225103245420673
    a4 = 6.33671063204306
    a5 = -1.5002740884513532e-12
    a6 = -47.05856202921235
    term1 = a0 * ((1 / R) ** a1) * (T ** a2) * np.log(t + 1)
    term2 = a3 * T * np.sqrt(theta0) * (1 / R ** a4)
    term3 = a5 * (theta0 ** 2) * t * np.exp(-a6 / R)
    return term1 + term2 + term3


def calculate_a_b_P(x_values_df, R, delta_current, theta_current):
    """Projected-area half-axes (a, b) and Ramanujan neck perimeter P (Section 2.5.2)."""
    x1, x2, x3 = get_x_values_for_R(x_values_df, R)
    common_term = (x1 * (theta_current ** 2) - x2 * theta_current + x3) * (delta_current ** 0.49)
    denominator = (
        (-6e-9 * (theta_current ** 4))
        + (8e-7 * (theta_current ** 3))
        + (2e-5 * (theta_current ** 2))
        - (0.015 * theta_current)
        + 1
    )
    term1 = common_term / denominator
    factor = 1 + ((0.11 * delta_current) / (term1 + common_term))
    a = term1 * factor
    b = common_term * factor
    P = np.pi * (3 * (a + b) - np.sqrt((3 * a + b) * (a + 3 * b)))
    return a, b, P


def calculate_D_eff(ddelta, T, delta_current, a, b, P):
    """Back-solve the mass-conservation law (Eq. 4) for D_eff [nm^2/s]."""
    psi_rad = np.deg2rad(PHI)
    denominator_term = (2 / delta_current) - ((P / (a * b)) * np.sin(psi_rad))
    numerator = K_BOLTZMANN * T * (ddelta * 1e9) * a * b * np.sqrt(a * b)
    denominator = 2 * OMEGA * P * GAMMA_S * denominator_term
    return numerator / denominator


def calculate_tau_eff(dtheta, a, b):
    """Back-solve the angular-momentum-conservation law (Eq. 5) for Gamma_eff [kg/s]."""
    return (dtheta / 1e-12) * 2 * ETA_C * (a ** 2) * (b ** 2)


# --------------------------------------------------------------------------- #
# Forward Euler integration of the coupled delta-theta evolution
# --------------------------------------------------------------------------- #
def euler_forward_integration(x_values_df, R, T, theta0_initial):
    """Integrate delta and theta forward in time, returning a per-step record.

    Integration stops when theta starts to decrease (physically invalid) or when
    the neck size delta reaches the 2R coalescence limit. Each record row holds
    both back-solved material properties (D_eff and tau_eff) for the step.
    """
    delta_current = DELTA0_INITIAL
    theta_current = theta0_initial
    records = []

    a0, b0, P0 = calculate_a_b_P(x_values_df, R, delta_current, theta_current)
    records.append(_row(0, TIME_STEPS[0], delta_current, 0.0, theta_current, 0.0,
                        a0, b0, P0, 0.0, 0.0, R))

    for i in range(len(TIME_STEPS) - 1):
        current_time = TIME_STEPS[i]
        dt = TIME_STEPS[i + 1] - TIME_STEPS[i]

        ddelta = calculate_ddelta(R, T, theta_current, current_time)
        dtheta = calculate_dtheta(R, T, theta_current, current_time)
        a, b, P = calculate_a_b_P(x_values_df, R, delta_current, theta_current)
        D_eff = calculate_D_eff(ddelta, T, delta_current, a, b, P)
        tau_eff = calculate_tau_eff(dtheta, a, b)

        # Euler forward step (delta in nm via SI conversion; theta in degrees).
        delta1 = ((delta_current * 1e-9) + (ddelta * (dt * 1e-12))) / 1e-9
        theta1 = theta_current + (dtheta * dt)

        if theta1 < theta_current:  # rotation reversal -> stop
            break

        records.append(_row(i + 1, TIME_STEPS[i + 1], delta1, ddelta, theta1, dtheta,
                            a, b, P, D_eff, tau_eff, R))

        if delta1 >= 2 * R:  # coalescence limit reached -> stop
            break

        delta_current, theta_current = delta1, theta1

    return pd.DataFrame(records)


def _row(step, time_ps, delta, ddelta, theta, dtheta, a, b, P, D_eff, tau_eff, R):
    return {
        "Time_Step": step,
        "Time_ps": time_ps,
        "delta (nm)": delta,
        "ddelta (m/s)": ddelta,
        "theta (deg)": theta,
        "dtheta (deg/ps)": dtheta,
        "a": a,
        "b": b,
        "P": P,
        "D_eff (nm^2/s)": D_eff,
        "tau_eff (kg/s)": tau_eff,
        "2R (nm)": 2 * R,
    }


def generate_synthetic_dataset(x_values_df,
                               radius_values=None, temperature_values=None,
                               angle_values=None, progress=True):
    """Sweep the R x T x theta0 design of experiments and stack all trajectories."""
    radius_values = radius_values or RADIUS_VALUES
    temperature_values = temperature_values or TEMPERATURE_VALUES
    angle_values = angle_values or ANGLE_VALUES

    frames = []
    for R in radius_values:
        for T in temperature_values:
            for theta0 in angle_values:
                df = euler_forward_integration(x_values_df, R, T, theta0)
                if len(df) <= 1:
                    continue
                df.insert(0, "R_nm", R)
                df.insert(1, "T_K", T)
                df.insert(2, "theta0_deg", theta0)
                frames.append(df)
                if progress:
                    print(f"  R={R} nm, T={T} K, theta0={theta0} deg -> {len(df)} steps")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
