import subprocess, tempfile
from pathlib import Path
import matplotlib.pyplot as plt, numpy as np, pandas as pd

ENGINE = Path("build/planted_engine")
RESULTS_DIR, FIGURES_DIR = Path("results"), Path("figures")
METHODS = ["No_GSR", "Mean_GSR", "Lag_Adjusted_GSR", "Arousal_Preserving_Reg", "Oracle_Physio_Reg"]
LABELS = {"No_GSR": "No GSR", "Mean_GSR": "Mean GSR", "Lag_Adjusted_GSR": "Lag-Adjusted GSR", "Arousal_Preserving_Reg": "Arousal-Preserving Reg", "Oracle_Physio_Reg": "Oracle Physio Reg"}
COLORS = {"No_GSR": "#7f8c8d", "Mean_GSR": "#c0392b", "Lag_Adjusted_GSR": "#2980b9", "Arousal_Preserving_Reg": "#16a085", "Oracle_Physio_Reg": "#2c3e50"}

def run_single(out_dir: Path, vascular_scale: float, seed: int) -> pd.DataFrame:
    subprocess.run([str(ENGINE), "--vascular-scale", f"{vascular_scale:.2f}", "--arousal-scale", "0.85", "--neural-scale", "1.00", "--noise-scale", "0.45", "--seed", str(seed), "--out-dir", str(out_dir)], check=True)
    df = pd.read_csv(out_dir / "metrics_summary.csv")
    df["vascular_scale"], df["seed"] = vascular_scale, seed
    return df

def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True); FIGURES_DIR.mkdir(exist_ok=True)
    records = []
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)
        for v in [0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00]:
            for s in range(100, 110):
                records.append(run_single(p, v, s))
    sweep_df = pd.concat(records, ignore_index=True)
    sweep_df.to_csv(RESULTS_DIR / "benchmark_sweep.csv", index=False)
    run_single(RESULTS_DIR, 1.00, 42)
    traces = pd.read_csv(RESULTS_DIR / "representative_traces.csv")
    summary = sweep_df.groupby(["method", "vascular_scale"], as_index=False).agg(fc_r_mean=("neural_fc_r", "mean"), fc_r_sd=("neural_fc_r", "std"), arousal_r2_mean=("arousal_r2_retained", "mean"), arousal_r2_sd=("arousal_r2_retained", "std"), vasc_r2_mean=("vascular_r2_leaked", "mean"), vasc_r2_sd=("vascular_r2_leaked", "std"))
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=300)
    for m in METHODS:
        sub = summary[summary["method"] == m].sort_values("vascular_scale")
        axes[0].plot(sub["vascular_scale"], sub["fc_r_mean"], marker="o", linewidth=2.0, markersize=4.5, color=COLORS[m], label=LABELS[m])
        axes[0].fill_between(sub["vascular_scale"], sub["fc_r_mean"] - sub["fc_r_sd"], sub["fc_r_mean"] + sub["fc_r_sd"], color=COLORS[m], alpha=0.12)
    axes[0].set_title("A. Ground-Truth Neural FC Recovery", fontweight="bold", loc="left")
    axes[0].set_xlabel("Vascular-to-Neural Amplitude Ratio"); axes[0].set_ylabel("FC Edge Correlation with Ground Truth (r)"); axes[0].set_ylim(0.25, 1.01); axes[0].grid(alpha=0.25, linestyle="--")
    at_one = summary[summary["vascular_scale"] == 1.00].set_index("method").loc[METHODS]
    x, w = np.arange(len(METHODS)), 0.36
    axes[1].bar(x - w/2, at_one["arousal_r2_mean"], width=w, yerr=at_one["arousal_r2_sd"], capsize=3, color="#1f78b4", label="Arousal Variance Retained (R²)")
    axes[1].bar(x + w/2, at_one["vasc_r2_mean"], width=w, yerr=at_one["vasc_r2_sd"], capsize=3, color="#e31a1c", alpha=0.85, label="Vascular Variance Leaked (R²)")
    axes[1].set_title("B. Signal Preservation vs. Nuisance Leakage", fontweight="bold", loc="left"); axes[1].set_xticks(x); axes[1].set_xticklabels([LABELS[m].replace(" ", "\n") for m in METHODS], fontsize=8.5); axes[1].set_ylabel("Explained Variance (R²)"); axes[1].set_ylim(0.0, 0.60); axes[1].legend(frameon=False, fontsize=8.5, loc="upper right"); axes[1].grid(axis="y", alpha=0.25, linestyle="--")
    win = traces[(traces["time_sec"] >= 60.0) & (traces["time_sec"] <= 210.0)]
    axes[2].plot(win["time_sec"], win["gt_arousal"], color="#111111", linewidth=2.2, label="True Arousal State")
    axes[2].plot(win["time_sec"], win["mean_gsr_p90"], color="#c0392b", linestyle="--", linewidth=1.4, label="Mean GSR")
    axes[2].plot(win["time_sec"], win["arousal_pres_p90"], color="#16a085", linewidth=1.7, label="Arousal-Preserving")
    axes[2].set_title("C. Slow State Tracking in Lagged Venous Parcel", fontweight="bold", loc="left"); axes[2].set_xlabel("Scan Time (s)"); axes[2].set_ylabel("Normalized BOLD Amplitude (z)"); axes[2].legend(frameon=False, fontsize=8.5, loc="upper right"); axes[2].grid(alpha=0.25, linestyle="--")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=5, frameon=False, fontsize=9)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIGURES_DIR / "main_result.png", bbox_inches="tight")
    print(f"Saved sweep table ({len(sweep_df)} rows) and figures/main_result.png")

if __name__ == "__main__":
    main()
