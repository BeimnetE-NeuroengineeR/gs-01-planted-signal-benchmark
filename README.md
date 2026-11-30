# gs-01-planted-signal-benchmark

**Synthetic Ground-Truth Benchmark for Global Signal Regression (GSR) and Selective Physiological Cleanup in fMRI**

## Regimes Evaluated

- **No_GSR**: Uncorrected BOLD time series.
- **Mean_GSR**: Ordinary least-squares regression of the whole-brain spatial mean.
- **Lag_Adjusted_GSR**: Parcel-wise optimal-lag regression using high-frequency global signal cross-correlation.
- **Arousal_Preserving_Reg**: Removes lag-shifted vascular fluctuations while preserving the slow arousal component.
- **Oracle_Physio_Reg**: Upper-bound reference regressing out planted vascular and arousal sources.

## Reproducibility

```bash
g++ -O3 -std=c++17 src/planted_engine.cpp -o build/planted_engine
python3 tests/verify_gate.py
python3 scripts/run_sweep.py
```

![Benchmark Results](figures/main_result.png)
