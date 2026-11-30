# gs-01-planted-signal-benchmark

## Executive Summary

Whole-brain Global Signal Regression (GSR) in resting-state fMRI removes systemic vascular nuisance at the cost of attenuating slow autonomic arousal and state-related fluctuations. This repository establishes a ground-truth C++17 and Python benchmark that separates lag-shifted vascular oscillations from slow arousal dynamics, demonstrating that selective arousal-preserving regression retains state variance and improves functional connectivity recovery over uncleaned or blindly projected signals.

## Why This Is Done & Scientific Rationale

The fMRI global signal is a composite mixture rather than a pure noise floor. It simultaneously reflects modular neural activity, slow arousal/vigilance shifts, and propagating systemic low-frequency oscillations (sLFOs) with parcel-specific hemodynamic transit lags.

Blind GSR treats global variance as uniform nuisance, stripping arousal-linked signal that carries behavioral, autonomic, and clinical information. Conversely, omitting GSR leaves strong vascular covariance embedded across parcels, inflating spurious connectivity and obscuring true neural network structure. Isolating nuisance via high-frequency lag alignment while protecting the slow arousal subspace tests whether selective cleanup resolves this trade-off.

## Approaches & Why C++17 + Python Are Combined

- **C++17 Simulation & Regression Engine (`src/planted_engine.cpp`)**: Generates causal double-gamma HRF neural dynamics, slow arousal waves, lag-shifted sLFO vascular components, and parcel-wise cross-correlation lag estimation (`-O3`). Compiling directly to native machine code makes multi-seed parameter sweeps across 100 parcels and 600 TRs fast and deterministic.
- **Python Verification & Sweep Suite (`tests/verify_gate.py`, `scripts/run_sweep.py`)**: Orchestrates automated invariant gates (asymptotic recovery, relative arousal retention, vascular suppression, and shuffled-label nulls), parameter sweeps, statistical aggregation, and publication figures (`figures/main_result.png`).

## What the Results Tell About the Core Claim

At baseline (`vascular_scale = 1.0`, `arousal_scale = 0.85`, `noise_scale = 0.45`, `seed = 42`):

- **`No_GSR`**: High vascular leakage (`0.4086`) depresses ground-truth neural FC recovery (`r = 0.4611`).
- **`Mean_GSR`**: Lowers vascular leakage (`0.1402`) and raises FC recovery (`r = 0.5829`), but reduces arousal retention (`R² = 0.0487` vs. `0.1664` uncleaned).
- **`Lag_Adjusted_GSR`**: Aligning per-parcel vascular lags achieves strong neural FC recovery (`r = 0.8686`) and low vascular leakage (`0.0502`), while removing arousal variance (`R² = 0.0618`).
- **`Arousal_Preserving_Reg`**: Preserves arousal tracking (`R² = 0.2922`) while keeping vascular leakage low (`0.0700`) and improving FC recovery (`r = 0.7326`) over `No_GSR` and `Mean_GSR`.
- **`Oracle_Physio_Reg`**: Defines the empirical upper bound (`r = 0.9938`) when true planted nuisance sources are removed.

These results support the core claim: **selective, lag-aware nuisance removal can suppress vascular contamination without discarding slow arousal variance**, though full state preservation remains bounded when slow arousal and global fluctuations overlap spectrally.

## Validation Roadmap (`gs-02` and `gs-03`)

1. **`gs-02-arousal-outcomes-real-data` (Julia + `nilearn`)**: Tests whether spatiotemporal decomposition and selective cleanup preserve arousal-linked dynamics on real and physiological resting-state fMRI time series.
2. **`gs-03` (Sensor-Free ABIDE Reconstruction)**: Evaluates sensor-free signal reconstruction on ABIDE cohorts where external physiological recordings are unavailable, testing robustness across clinical and control groups.

## Reproducibility

```bash
g++ -O3 -std=c++17 src/planted_engine.cpp -o build/planted_engine
python3 tests/verify_gate.py
python3 scripts/run_sweep.py
```

![Benchmark Results](figures/main_result.png)
