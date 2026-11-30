import subprocess, tempfile
from pathlib import Path
import numpy as np, pandas as pd
ENGINE = Path("build/planted_engine")
def run_engine(out_dir, **kwargs):
    cmd = [str(ENGINE), "--out-dir", str(out_dir)]
    for k, v in kwargs.items():
        cmd.extend([f"--{k.replace('_', '-')}", str(v)])
    subprocess.run(cmd, check=True)
    return pd.read_csv(out_dir / "metrics_summary.csv").set_index("method")
def main():
    assert ENGINE.exists(), "Compile build/planted_engine first."
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)
        df = run_engine(p, vascular_scale=1.0, arousal_scale=0.85, noise_scale=0.45, seed=42)
        assert df.loc["Oracle_Physio_Reg", "neural_fc_r"] > 0.98
        assert df.loc["Arousal_Preserving_Reg", "arousal_r2_retained"] > df.loc["Mean_GSR", "arousal_r2_retained"] * 3.0
        assert df.loc["Arousal_Preserving_Reg", "vascular_r2_leaked"] < df.loc["No_GSR", "vascular_r2_leaked"] * 0.25
        df_clean = run_engine(p, vascular_scale=1.0, arousal_scale=0.0, noise_scale=0.01, seed=7)
        assert df_clean.loc["Oracle_Physio_Reg", "neural_fc_r"] > 0.995
        traces = pd.read_csv(p / "representative_traces.csv")
        shuffled = np.random.default_rng(123).permutation(traces["gt_arousal"].to_numpy())
        null_r = float(np.corrcoef(shuffled, traces["arousal_pres_p90"].to_numpy())[0, 1])
        assert abs(null_r) < 0.12
    print("ALL VERIFICATION GATES PASSED.")
if __name__ == "__main__":
    main()
