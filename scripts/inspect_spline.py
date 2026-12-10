import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from pipeline.smooth import DT, SIGMA_S

IN = Path("data/processed/stage1_4")
PLOT_DIR = Path("results/stage1")
H = 0.01                                                    # 100 Hz
TAU = np.round(np.arange(-2.0, 3.0 + 1e-9, H), 2)           # 501 time points in the clip
print("smoothing sigma (s):", SIGMA_S)

clips = pd.read_parquet("data/processed/stage1_6/clips.parquet",
                        columns=["scenario_id", "vehicle_id", "role", "t", "a_s"])
scen = pd.read_parquet("data/processed/stage1_6/scenarios.parquet")
ok = scen[scen["status"] == "accepted"]
sample = pd.concat([g.sample(min(40, len(g)), random_state=0) for _, g in ok.groupby("source")])
need = clips[clips["scenario_id"].isin(sample["scenario_id"]) & clips["role"].isin(["ego", "hazard"])]
vids = sorted(need["vehicle_id"].unique())

# full trajectories of these cars (smoothing must use the whole trajectory, not only the 5 s clip)
files = [IN / "ngsim_geometry.parquet"] + sorted((IN / "highd").glob("highd_*.parquet"))
traj = pd.concat([pd.read_parquet(f, columns=["vehicle_id", "t", "x", "y"],
                                  filters=[("vehicle_id", "in", vids)]) for f in files])
traj = {v: g.sort_values("t") for v, g in traj.groupby("vehicle_id")}
print("cars loaded:", len(traj))

rows, examples = [], {}
for _, s in sample.iterrows():
    tg = s["t_onset"] + TAU                                  # the 100 Hz time grid of this clip
    for role in ["ego", "hazard"]:
        vid = s["ego_vehicle"] if role == "ego" else s["hazard_vehicle"]
        tr = traj[vid]
        t, x_raw = tr["t"].to_numpy(), tr["x"].to_numpy()
        x_smo = gaussian_filter1d(x_raw, SIGMA_S[s["source"]] / DT[s["source"]], mode="nearest")
        m = (t >= tg[0] - 1.0) & (t <= tg[-1] + 1.0)          # clip + 1 s margin on each side
        t_, xr, xs = t[m], x_raw[m], x_smo[m]
        ref = need[(need["scenario_id"] == s["scenario_id"]) & (need["vehicle_id"] == vid)]
        out = {"source": s["source"], "role": role, "ref_a": np.abs(ref["a_s"]).max()}

        xl = np.interp(tg, t_, xr)                            # 1. linear on raw positions
        al = np.diff(xl, 2) / H ** 2
        out["linear_a"], out["linear_j"] = np.abs(al).max(), np.abs(np.diff(al) / H).max()
        for name, xx in [("spline_raw", xr), ("spline_smooth", xs)]:   # 2. and 3.
            cs = CubicSpline(t_, xx)
            out[f"{name}_a"] = np.abs(cs(tg, 2)).max()
            out[f"{name}_j"] = np.abs(cs(tg, 3)).max()
            out[f"{name}_rmse"] = np.sqrt(np.mean((cs(ref["t"].to_numpy(), 2) - ref["a_s"].to_numpy()) ** 2))
        rows.append(out)
        if role == "hazard" and s["source"] not in examples:
            examples[s["source"]] = (s, ref, tg, al, CubicSpline(t_, xr), CubicSpline(t_, xs))

r = pd.DataFrame(rows)
pd.set_option("display.width", 160)
print("\n===== PEAK |ACCELERATION| in the clip, median over cars [m/s2] =====")
print(r.groupby("source")[["linear_a", "spline_raw_a", "spline_smooth_a", "ref_a"]].median().round(2).to_string())
print("\n===== PEAK |JERK| in the clip, median over cars [m/s3] =====")
print(r.groupby("source")[["linear_j", "spline_raw_j", "spline_smooth_j"]].median().round(1).to_string())
print("\n===== DIFFERENCE from step 1.3 acceleration a_s (RMSE), median over cars [m/s2] =====")
print(r.groupby("source")[["spline_raw_rmse", "spline_smooth_rmse"]].median().round(3).to_string())

# ---------- plot: acceleration of one hazard car per dataset, three methods + step 1.3
fig, ax = plt.subplots(1, 2, figsize=(15, 4.5))
for a, (src, (s, ref, tg, al, cr, cs)) in zip(ax, examples.items()):
    tau = tg - s["t_onset"]
    a.plot(tau[1:-1], al, color="0.75", lw=0.8, label="linear (raw)")
    a.plot(tau, cr(tg, 2), color="C1", lw=1.2, label="spline on raw positions")
    a.plot(tau, cs(tg, 2), color="C0", lw=2, label="spline on smoothed positions")
    a.plot(ref["t"] - s["t_onset"], ref["a_s"], "k.", ms=4, label="step 1.3 a_s (reference)")
    a.set_ylim(-15, 15); a.axvline(0, color="0.4", ls=":")
    a.set_title(f"{src}: hazard car {s['hazard_vehicle']} ({s['type']})", fontsize=10)
    a.set_xlabel("time from onset [s]"); a.set_ylabel("acceleration [m/s2] (cut at +-15)"); a.legend(fontsize=8)
fig.tight_layout()
fig.savefig(PLOT_DIR / "spline_methods_example.png", dpi=120)
print("\nplot saved:", PLOT_DIR / "spline_methods_example.png")