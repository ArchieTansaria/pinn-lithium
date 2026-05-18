# Physics-Informed Neural Networks for Predictive Failure Analysis of Lithium-Ion Batteries in Electric Vehicles

**Phase-1 Proof-of-Concept (PoC) Demo**  
B.Tech CSE — 6th Semester Major Project

---

## Overview

This repository contains a self-contained Python PoC that demonstrates the core technical feasibility of using Physics-Informed Neural Networks (PINNs) over conventional data-driven ML models for predicting the State of Health (SOH) of lithium-ion batteries in Electric Vehicles.

**Key Insight:** A pure ML model (e.g., LSTM/ANN) can hallucinate physically impossible predictions — such as SOH *increasing* — when encountering unseen operating conditions. A PINN embeds a monotonic degradation constraint derived from electrochemical aging laws, ensuring predictions remain physically consistent regardless of input distribution shift.

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the demo
python pinn_poc_demo.py
```

One command generates all artifacts, prints FR-mapped console output, and saves the comparison plot.

## Functional Requirements Demonstrated

| FR | Description | Status |
|----|------------|--------|
| FR1 | Data Ingestion — Synthetic CSV generation + Pandas parsing | Done |
| FR2 | Baseline ML Model — LSTM-like SOH predictions with anomaly hallucination | Done |
| FR3 | PINN Model — Physics-constrained monotonic degradation predictions | Done |
| FR5 | Visualization — Publication-quality dark-themed comparison plot | Done |
| FR6 | Evaluation Metrics — MAE, RMSE, % reduction, violation counts | Done |

## Generated Output

### Comparison Plot

![PINN vs Pure ML — SOH Prediction](output/pinn_demo_vs_lstm.png)

### Metrics Summary

| Metric | Pure ML | PINN | Reduction |
|--------|---------|------|-----------|
| MAE (all cycles) | 0.9649 | 0.1777 | **81.6%** |
| RMSE (all cycles) | 1.8445 | 0.2242 | **87.8%** |
| MAE (anomaly zone) | 3.1758 | 0.1641 | **94.8%** |
| RMSE (anomaly zone) | 3.9096 | 0.2023 | **94.8%** |
| Monotonic violations | 84 | **0** | — |

## Project Structure

```
pinn-lithium-poc/
├── pinn_poc_demo.py              # Main demo script (run this)
├── requirements.txt              # Python dependencies
├── README.md                     # This file
└── output/
    ├── synthetic_battery_data.csv # Generated synthetic dataset
    └── pinn_demo_vs_lstm.png      # Comparison plot (auto-generated)
```

## Dependencies

- Python 3.8+
- NumPy, Pandas, Matplotlib
- No deep learning frameworks required (instant execution)

## License

Academic use — 6th Semester Major Project
