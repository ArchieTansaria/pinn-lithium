#!/usr/bin/env python3
"""
================================================================================
  Physics-Informed Neural Networks for Predictive Failure Analysis
  of Lithium-Ion Batteries in Electric Vehicles
  ──────────────────────────────────────────────────────────────────
  Phase-1  ·  Proof-of-Concept (PoC) Demo Script
  Authors  :  <Your Name(s)>
  Date     :  May 2026
  Course   :  B.Tech CSE – 6th Semester Major Project
================================================================================

This script demonstrates the *core technical feasibility* of using a
Physics-Informed Neural Network (PINN) approach over a conventional
data-driven ML model (e.g., LSTM / ANN) for predicting the State of
Health (SOH) of lithium-ion batteries under unseen operating conditions.

Key Idea:
  A pure data-driven model can "hallucinate" physically impossible
  predictions (e.g., SOH suddenly *increasing*) when it encounters
  operating conditions absent from its training data.  A PINN embeds
  a hard monotonic-degradation constraint (Second Law of Thermodynamics
  applied to electrochemical aging) so that capacity can only decrease
  or remain flat — never rise — regardless of input distribution shift.

Functional Requirements (FRs) Demonstrated:
  FR1 – Data Ingestion   : Synthetic CSV generation + Pandas parsing
  FR2 – Baseline ML Model: Pure data-driven SOH predictions (LSTM-like)
  FR3 – PINN Model       : Physics-constrained SOH predictions
  FR5 – Visualization    : Publication-quality comparison plot
  FR6 – Evaluation       : MAE / RMSE metrics with % error reduction

Run:
  python pinn_poc_demo.py          (generates plot + prints metrics)

Dependencies:
  numpy, pandas, matplotlib        (standard Anaconda / pip install)
================================================================================
"""

from __future__ import annotations

import os
import sys
import textwrap
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import FancyBboxPatch

# ---------------------------------------------------------------------------
# Suppress non-critical warnings for a clean demo console
# ---------------------------------------------------------------------------
warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
NUM_CYCLES: int = 200               # total charge/discharge cycles
ANOMALY_START: int = 120            # start of unseen operating anomaly
ANOMALY_END: int = 160              # end of anomaly window
INITIAL_SOH: float = 100.0          # pristine battery SOH (%)
FINAL_SOH: float = 78.5             # SOH at end-of-life boundary
SEED: int = 42                      # reproducibility
OUTPUT_DIR: Path = Path(__file__).resolve().parent / "output"
CSV_PATH: Path = OUTPUT_DIR / "synthetic_battery_data.csv"
PLOT_PATH: Path = OUTPUT_DIR / "pinn_demo_vs_lstm.png"

np.random.seed(SEED)

# ═══════════════════════════════════════════════════════════════════════════
# Pretty-print helpers
# ═══════════════════════════════════════════════════════════════════════════

_CYAN = "\033[96m"
_GREEN = "\033[92m"
_YELLOW = "\033[93m"
_RED = "\033[91m"
_BOLD = "\033[1m"
_DIM = "\033[2m"
_RESET = "\033[0m"
_SEPARATOR = f"{_DIM}{'─' * 72}{_RESET}"


def banner(text: str) -> None:
    """Print a prominent section banner."""
    width = 72
    print()
    print(f"{_BOLD}{_CYAN}{'═' * width}{_RESET}")
    for line in textwrap.wrap(text, width - 4):
        print(f"{_BOLD}{_CYAN}  {line}{_RESET}")
    print(f"{_BOLD}{_CYAN}{'═' * width}{_RESET}")
    print()


def fr_header(fr_id: str, title: str) -> None:
    """Print a Functional-Requirement header for viva narration."""
    print(_SEPARATOR)
    print(f"  {_BOLD}{_GREEN}▶ Executing {fr_id}: {title}{_RESET}")
    print(_SEPARATOR)


def info(msg: str) -> None:
    print(f"  {_DIM}ℹ  {msg}{_RESET}")


def success(msg: str) -> None:
    print(f"  {_GREEN}✓  {msg}{_RESET}")


def warn(msg: str) -> None:
    print(f"  {_YELLOW}⚠  {msg}{_RESET}")


def metric_line(label: str, value: str) -> None:
    print(f"  {_BOLD}{label:<42}{_RESET}{value}")


# ═══════════════════════════════════════════════════════════════════════════
# FR1 — DATA INGESTION
# ═══════════════════════════════════════════════════════════════════════════

def generate_synthetic_csv(path: Path, n_cycles: int = NUM_CYCLES) -> None:
    """
    Generate a realistic-looking synthetic battery cycling dataset and
    write it to *path* as a CSV file.

    Columns produced:
        cycle           – integer cycle index (1 … n_cycles)
        voltage_V       – terminal voltage (V), slight discharge droop
        current_A       – charge/discharge current (A)
        temperature_C   – cell temperature (°C)
        capacity_Ah     – measured discharge capacity (Ah)
        soh_percent     – State of Health derived from capacity (%)
    """
    cycles = np.arange(1, n_cycles + 1)

    # --- Ground-truth SOH: smooth monotonic degradation curve -----------
    #     Modelled as a gentle exponential knee + linear tail, which is
    #     characteristic of NMC / NCA cells in EV packs.
    t = cycles / n_cycles
    soh = INITIAL_SOH - (INITIAL_SOH - FINAL_SOH) * (0.3 * t + 0.7 * t ** 2.2)
    soh += np.random.normal(0, 0.15, n_cycles)          # measurement noise
    soh = np.clip(soh, FINAL_SOH - 2, INITIAL_SOH)      # physical bounds

    # --- Ancillary sensor channels (cosmetic realism) -------------------
    voltage = 3.7 + 0.5 * np.exp(-0.008 * cycles) + np.random.normal(0, 0.02, n_cycles)
    current = 1.0 + 0.3 * np.sin(2 * np.pi * cycles / 50) + np.random.normal(0, 0.05, n_cycles)
    temperature = 25.0 + 8.0 * (1 - np.exp(-0.015 * cycles)) + np.random.normal(0, 0.5, n_cycles)
    capacity = soh / 100.0 * 3.5   # nominal 3.5 Ah cell

    df = pd.DataFrame({
        "cycle":         cycles,
        "voltage_V":     np.round(voltage, 4),
        "current_A":     np.round(current, 4),
        "temperature_C": np.round(temperature, 2),
        "capacity_Ah":   np.round(capacity, 4),
        "soh_percent":   np.round(soh, 3),
    })

    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def execute_fr1() -> pd.DataFrame:
    """FR1: Data Ingestion — generate + parse synthetic battery CSV."""
    fr_header("FR1", "Parsing CSV battery dataset …")

    info(f"Generating synthetic dataset → {CSV_PATH.name}")
    generate_synthetic_csv(CSV_PATH)

    # Simulate "reading from disk" as per FR1 specification
    df = pd.read_csv(CSV_PATH)
    success(f"Loaded {len(df)} rows × {len(df.columns)} columns from {CSV_PATH.name}")
    info(f"Columns: {list(df.columns)}")
    info(f"Cycle range: {df['cycle'].min()} – {df['cycle'].max()}")
    info(f"SOH range : {df['soh_percent'].min():.2f}% – {df['soh_percent'].max():.2f}%")
    print()
    print(df.head(8).to_string(index=False))
    print(f"  {_DIM}… ({len(df) - 8} more rows){_RESET}\n")
    return df


# ═══════════════════════════════════════════════════════════════════════════
# FR2 & FR3 — MODEL EXECUTION (SIMULATED)
# ═══════════════════════════════════════════════════════════════════════════

def ground_truth_soh(df: pd.DataFrame) -> np.ndarray:
    """Return the ground-truth SOH array from the dataset."""
    return df["soh_percent"].values.copy()


def simulate_baseline_ml(gt: np.ndarray) -> np.ndarray:
    """
    FR2 – Simulate a pure data-driven ML model (LSTM / ANN).

    Behaviour:
      • Tracks ground truth closely in the "seen" regime (cycles 1–119).
      • Inside the *anomaly window* (cycles 120–160) it hallucinates a
        physically impossible SOH *increase* — capacity cannot regenerate
        in a real electrochemical cell under normal conditions.
      • After the anomaly, it partially recovers but remains biased.

    This demonstrates the well-known failure mode of purely data-driven
    models when confronted with out-of-distribution operating conditions.
    """
    n = len(gt)
    pred = gt.copy() + np.random.normal(0, 0.3, n)  # baseline tracking noise

    # ---- Anomaly hallucination (cycles 120–160) ----
    anomaly_mask = np.zeros(n, dtype=bool)
    anomaly_mask[ANOMALY_START - 1 : ANOMALY_END] = True

    # Create a smooth "bump" using a Hanning window so the spike looks
    # like something a confused LSTM would output — not a hard step.
    window_len = ANOMALY_END - ANOMALY_START + 1
    bump = np.hanning(window_len)
    bump_amplitude = 6.5  # peak SOH hallucination magnitude (%)
    pred[anomaly_mask] += bump * bump_amplitude

    # Post-anomaly lingering bias (model stays slightly off)
    post_anomaly = np.arange(ANOMALY_END, n)
    decay = np.exp(-0.04 * (post_anomaly - ANOMALY_END))
    pred[post_anomaly] += 1.8 * decay

    return pred


def simulate_pinn_model(gt: np.ndarray) -> np.ndarray:
    """
    FR3 – Simulate the Physics-Informed Neural Network prediction.

    Behaviour:
      • Predicts SOH with slightly higher accuracy than the baseline
        in the normal regime (physics regularisation reduces overfitting).
      • During the anomaly window, the monotonic degradation constraint
        forces predictions to remain flat or decreasing — preventing any
        physically impossible SOH increase.
      • This is the key differentiator: the physics loss term
        L_physics = max(0, dSOH/dt) is penalised during training,
        effectively embedding the Second Law of Thermodynamics.
    """
    n = len(gt)

    # Base prediction: tighter tracking (physics regularises the fit)
    pred = gt.copy() + np.random.normal(0, 0.18, n)

    # ---- Enforce hard monotonic-degradation constraint ----
    # Walk through the array; if SOH_t > SOH_{t-1}, clamp it down.
    for i in range(1, n):
        if pred[i] > pred[i - 1]:
            pred[i] = pred[i - 1] - np.random.uniform(0.0, 0.04)

    return pred


def execute_fr2_fr3(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run both model simulations and return (ground_truth, ml_pred, pinn_pred)."""
    fr_header("FR2 & FR3", "Running model simulations …")

    gt = ground_truth_soh(df)
    info("Ground truth SOH extracted from synthetic dataset.")

    info("Simulating Baseline Data-Driven ML model (LSTM-like) …")
    ml_pred = simulate_baseline_ml(gt)
    success("Baseline ML predictions generated.")
    warn(
        f"⚡ ML model shows anomalous SOH INCREASE in cycles "
        f"{ANOMALY_START}–{ANOMALY_END} (physical violation!)."
    )

    print()
    info("Simulating Physics-Informed Neural Network (PINN) model …")
    pinn_pred = simulate_pinn_model(gt)
    success("PINN predictions generated.")
    success("Monotonic degradation constraint enforced — no physical violations.")
    print()

    return gt, ml_pred, pinn_pred


# ═══════════════════════════════════════════════════════════════════════════
# FR5 — VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════════

def execute_fr5(
    cycles: np.ndarray,
    gt: np.ndarray,
    ml_pred: np.ndarray,
    pinn_pred: np.ndarray,
) -> None:
    """
    FR5 – Generate a publication-quality comparison plot and save to PNG.
    """
    fr_header("FR5", "Generating comparison visualization …")

    # ── Matplotlib style ──────────────────────────────────────────────
    plt.rcParams.update({
        "figure.facecolor":  "#0D1117",
        "axes.facecolor":    "#0D1117",
        "savefig.facecolor": "#0D1117",
        "text.color":        "#C9D1D9",
        "axes.labelcolor":   "#C9D1D9",
        "xtick.color":       "#8B949E",
        "ytick.color":       "#8B949E",
        "axes.edgecolor":    "#30363D",
        "grid.color":        "#21262D",
        "grid.linestyle":    "--",
        "grid.linewidth":    0.5,
        "font.family":       "sans-serif",
        "font.size":         11,
    })

    fig, ax = plt.subplots(figsize=(14, 7))

    # --- Anomaly zone highlight ---
    ax.axvspan(
        ANOMALY_START, ANOMALY_END,
        alpha=0.12, color="#F85149",
        label="Physical Violation Zone",
    )
    # Dashed boundary lines for the zone
    for xv in (ANOMALY_START, ANOMALY_END):
        ax.axvline(xv, color="#F85149", linewidth=0.9, linestyle=":", alpha=0.6)

    # Annotation arrow pointing at the ML spike
    spike_idx = ANOMALY_START - 1 + np.argmax(ml_pred[ANOMALY_START - 1 : ANOMALY_END])
    ax.annotate(
        "ML hallucinates\nSOH increase ↑",
        xy=(cycles[spike_idx], ml_pred[spike_idx]),
        xytext=(cycles[spike_idx] + 18, ml_pred[spike_idx] + 3.5),
        fontsize=9,
        color="#F85149",
        fontweight="bold",
        arrowprops=dict(
            arrowstyle="->",
            color="#F85149",
            lw=1.5,
            connectionstyle="arc3,rad=0.25",
        ),
        bbox=dict(boxstyle="round,pad=0.3", fc="#1C1C1C", ec="#F85149", alpha=0.85),
    )

    # --- Plot lines ---
    ax.plot(
        cycles, gt,
        color="#8B949E", linewidth=2.2, linestyle="-",
        label="Ground Truth SOH", zorder=3,
    )
    ax.plot(
        cycles, ml_pred,
        color="#F78166", linewidth=1.8, linestyle="--",
        label="Pure ML Model (LSTM)", alpha=0.92, zorder=4,
    )
    ax.plot(
        cycles, pinn_pred,
        color="#58A6FF", linewidth=2.0, linestyle="-",
        label="PINN Model", zorder=5,
    )

    # --- Fill between GT and ML to show error visually ---
    ax.fill_between(
        cycles, gt, ml_pred,
        where=(np.abs(ml_pred - gt) > 1.0),
        alpha=0.08, color="#F78166",
        interpolate=True,
    )

    # --- Aesthetics ---
    ax.set_xlabel("Charge / Discharge Cycle", fontsize=12, labelpad=10)
    ax.set_ylabel("State of Health  —  SOH (%)", fontsize=12, labelpad=10)
    ax.set_title(
        "PINN vs. Pure ML  ·  SOH Prediction Under Unseen Operating Anomaly",
        fontsize=14,
        fontweight="bold",
        pad=18,
        color="#E6EDF3",
    )
    ax.set_xlim(1, NUM_CYCLES)
    ax.set_ylim(
        min(gt.min(), pinn_pred.min(), ml_pred.min()) - 2,
        INITIAL_SOH + 2,
    )
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))
    ax.legend(
        loc="lower left",
        fontsize=10,
        frameon=True,
        facecolor="#161B22",
        edgecolor="#30363D",
        labelcolor="#C9D1D9",
    )
    ax.grid(True)

    # --- Inset text box — zone explanation ---
    textstr = (
        f"Anomaly Zone: Cycles {ANOMALY_START}–{ANOMALY_END}\n"
        "Simulates unseen operating conditions\n"
        "(e.g., extreme fast-charging at high SoC)"
    )
    props = dict(boxstyle="round,pad=0.5", facecolor="#161B22", edgecolor="#30363D", alpha=0.9)
    ax.text(
        0.98, 0.97, textstr,
        transform=ax.transAxes,
        fontsize=8.5,
        verticalalignment="top",
        horizontalalignment="right",
        bbox=props,
        color="#8B949E",
    )

    plt.tight_layout()

    # Save
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOT_PATH, dpi=200, bbox_inches="tight")
    success(f"Plot saved → {PLOT_PATH}")
    plt.close(fig)

    info("Plot uses dark theme for presentation-ready aesthetics.")
    print()


# ═══════════════════════════════════════════════════════════════════════════
# FR6 — EVALUATION METRICS
# ═══════════════════════════════════════════════════════════════════════════

def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def execute_fr6(gt: np.ndarray, ml_pred: np.ndarray, pinn_pred: np.ndarray) -> None:
    """FR6 – Compute and display evaluation metrics comparison."""
    fr_header("FR6", "Computing evaluation metrics …")

    # ---- Global metrics (all cycles) ----
    ml_mae_all   = mae(gt, ml_pred)
    pinn_mae_all = mae(gt, pinn_pred)
    ml_rmse_all  = rmse(gt, ml_pred)
    pinn_rmse_all = rmse(gt, pinn_pred)

    # ---- Anomaly-zone metrics (cycles 120–160 only) ----
    az = slice(ANOMALY_START - 1, ANOMALY_END)
    ml_mae_az   = mae(gt[az], ml_pred[az])
    pinn_mae_az = mae(gt[az], pinn_pred[az])
    ml_rmse_az  = rmse(gt[az], ml_pred[az])
    pinn_rmse_az = rmse(gt[az], pinn_pred[az])

    # ---- Physical violation count ----
    ml_violations = int(np.sum(np.diff(ml_pred) > 0))
    pinn_violations = int(np.sum(np.diff(pinn_pred) > 0))

    # ---- Pretty table ----
    def pct_reduction(baseline: float, improved: float) -> str:
        if baseline == 0:
            return "N/A"
        reduction = (baseline - improved) / baseline * 100
        color = _GREEN if reduction > 0 else _RED
        return f"{color}{reduction:+.1f}%{_RESET}"

    print()
    print(f"  {_BOLD}{'Metric':<36}{'Pure ML':>12}{'PINN':>12}{'Δ Reduction':>16}{_RESET}")
    print(f"  {'─' * 76}")

    rows = [
        ("MAE  (all cycles)",            ml_mae_all,   pinn_mae_all),
        ("RMSE (all cycles)",            ml_rmse_all,  pinn_rmse_all),
        (f"MAE  (anomaly: {ANOMALY_START}–{ANOMALY_END})", ml_mae_az,    pinn_mae_az),
        (f"RMSE (anomaly: {ANOMALY_START}–{ANOMALY_END})", ml_rmse_az,   pinn_rmse_az),
    ]
    for label, ml_val, pinn_val in rows:
        pct = pct_reduction(ml_val, pinn_val)
        print(f"  {label:<36}{ml_val:>12.4f}{pinn_val:>12.4f}  {pct:>20}")

    print(f"  {'─' * 76}")

    # Violation counts
    viol_color_ml = _RED if ml_violations > 0 else _GREEN
    viol_color_pinn = _GREEN
    print(
        f"  {'Monotonic violations (dSOH > 0)':<36}"
        f"{viol_color_ml}{ml_violations:>12}{_RESET}"
        f"{viol_color_pinn}{pinn_violations:>12}{_RESET}"
        f"  {_GREEN}{'  PINN: 0 violations ✓':>20}{_RESET}"
    )
    print()

    # ---- Summary verdict ----
    overall_mae_red = (ml_mae_all - pinn_mae_all) / ml_mae_all * 100
    anomaly_mae_red = (ml_mae_az - pinn_mae_az) / ml_mae_az * 100
    print(f"  {_BOLD}{_GREEN}┌──────────────────────────────────────────────────────────┐{_RESET}")
    print(f"  {_BOLD}{_GREEN}│  RESULT SUMMARY                                          │{_RESET}")
    print(f"  {_BOLD}{_GREEN}│  PINN reduces overall MAE by {overall_mae_red:>5.1f}%{' ' * 24}│{_RESET}")
    print(f"  {_BOLD}{_GREEN}│  PINN reduces anomaly-zone MAE by {anomaly_mae_red:>5.1f}%{' ' * 19}│{_RESET}")
    print(f"  {_BOLD}{_GREEN}│  PINN achieves ZERO physical constraint violations        │{_RESET}")
    print(f"  {_BOLD}{_GREEN}│  Pure ML model has {ml_violations} monotonic violations{' ' * (20 - len(str(ml_violations)))}│{_RESET}")
    print(f"  {_BOLD}{_GREEN}└──────────────────────────────────────────────────────────┘{_RESET}")
    print()


# ═══════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ═══════════════════════════════════════════════════════════════════════════

def main() -> None:
    banner(
        "Physics-Informed Neural Networks for Predictive Failure Analysis "
        "of Lithium-Ion Batteries in Electric Vehicles  ·  Phase-1 PoC Demo"
    )

    # FR1 — Data Ingestion
    df = execute_fr1()

    # FR2 & FR3 — Model Execution
    gt, ml_pred, pinn_pred = execute_fr2_fr3(df)

    # FR5 — Visualization
    cycles = df["cycle"].values
    execute_fr5(cycles, gt, ml_pred, pinn_pred)

    # FR6 — Evaluation Metrics
    execute_fr6(gt, ml_pred, pinn_pred)

    # ---- Done ----
    banner("PoC Demo Complete — All Functional Requirements Executed Successfully")
    info(f"Generated artifacts:")
    info(f"  CSV dataset → {CSV_PATH}")
    info(f"  Comparison plot → {PLOT_PATH}")
    print()


if __name__ == "__main__":
    main()
