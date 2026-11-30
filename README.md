# gs-01 & gs-02: Selective Global Signal Regression Benchmark

## Key Empirical Findings (`gs-01`)

In the C++17 synthetic ground-truth benchmark (`vascular_scale = 1.0`, `arousal_scale = 0.85`, `noise_scale = 0.45`, `seed = 42`):

- **`No_GSR`**: High vascular leakage (`0.4086`) inflates shared variance and limits ground-truth neural FC recovery (`r = 0.4611`).
- **`Mean_GSR`**: Cuts vascular leakage (`0.1402`) and improves FC recovery (`r = 0.5829`), but strips most arousal variance (`R² = 0.0487` vs. `0.1664` uncleaned).
- **`Lag_Adjusted_GSR`**: Aligning per-parcel vascular transit lags achieves the strongest neural FC recovery (`r = 0.8686`) and lowest vascular leakage (`0.0502`), while removing arousal variance (`R² = 0.0618`).
- **`Arousal_Preserving_Reg`**: Preserves slow arousal tracking (`R² = 0.2922`) while suppressing vascular leakage (`0.0700`) and improving neural FC recovery (`r = 0.7326`) over both `No_GSR` and `Mean_GSR`.
- **`Oracle_Physio_Reg`**: Establishes the upper bound (`r = 0.9938`) when true planted physiological sources are removed.

## How These Results Shape Upcoming Validation Projects

1. **From synthetic planted waves to real-data arousal outcomes (`gs-02-arousal-outcomes-real-data`)**: Synthetic signals validate the mathematical trade-off between vascular suppression and arousal preservation under known ground truth. `gs-02` pairs Julia spatiotemporal decomposition with Python `nilearn` parcellation to test whether selective cleanup preserves arousal-linked trajectories on real/physiological resting-state time series without reintroducing vascular contamination.
2. **From physiological proxies to sensor-free ABIDE reconstruction (`gs-03`)**: Peripheral arousal recordings are often unavailable in large clinical cohorts. `gs-03` will test sensor-free signal reconstruction on ABIDE resting-state datasets to verify whether arousal-preserving cleanup remains reliable and informative for clinical group comparisons when direct physiological sensors are absent.

## Reproducibility

```bash
g++ -O3 -std=c++17 src/planted_engine.cpp -o build/planted_engine
python3 tests/verify_gate.py
python3 scripts/run_sweep.py
```

![Benchmark Results](figures/main_result.png)
