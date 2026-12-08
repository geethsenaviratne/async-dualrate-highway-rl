import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from pipeline.smooth import smooth_kinematics, flag_glitches, DT

PLOT_DIR = Path("results/stage1")
SIGMAS = [0.5, 0.75, 1.0]
MARGIN_S = 3.0          # ignore hard braking within 3 s of a glitch


def near(flag, df, seconds):
    """True if a flagged frame of the same vehicle lies within +-seconds."""
    w = 2 * int(round(seconds / DT[df["source"].iloc[0]])) + 1
    s = pd.Series(flag.astype(int), index=df.index)
    return (s.groupby(df["vehicle_id"], sort=False)
             .transform(lambda x: x.rolling(w, center=True, min_periods=1).max())
             .astype(bool).to_numpy())


ng = pd.read_parquet("data/processed/ngsim_common.parquet")
bad = flag_glitches(ng)
bad_zone = near(bad, ng, MARGIN_S)
print(f"NGSIM glitch frames: {bad.sum()} | vehicles with any glitch: "
      f"{ng.loc[bad, 'vehicle_id'].nunique()} of {ng['vehicle_id'].nunique()}")
print("vehicle us-101_p1_1347 flagged:", bool(bad[ng['vehicle_id'] == 'us-101_p1_1347'].any()))

hd = pd.read_parquet("data/processed/highd/highd_12.parquet")
print(f"highD 12 glitch frames: {flag_glitches(hd).sum()}")

rows, sm = [], {}
for s in SIGMAS:
    k = smooth_kinematics(ng, s)
    sm[s] = k
    hard = (k["a_s"] <= -3.5).to_numpy()
    for loc in ["us-101", "i-80"]:
        m = (ng["location"] == loc).to_numpy()
        rows.append({
            "location": loc, "sigma_s": s,
            "vehicles a<=-3.5 (all)": ng.loc[hard & m, "vehicle_id"].nunique(),
            "of which near a glitch": ng.loc[hard & m & bad_zone, "vehicle_id"].nunique(),
            "clean vehicles a<=-3.5": ng.loc[hard & m & ~bad_zone, "vehicle_id"].nunique(),
        })
print(pd.DataFrame(rows).to_string(index=False))

# --- plot 3 random CLEAN hard-braking NGSIM vehicles at sigma 0.5
clean = (sm[0.5]["a_s"] <= -3.5).to_numpy() & ~bad_zone
pick = pd.Series(ng.loc[clean, "vehicle_id"].unique()).sample(6, random_state=1).tolist()
fig, ax = plt.subplots(2, 6, figsize=(26, 6.5))
for c, vid in enumerate(pick):
    i_min = sm[0.5]["a_s"].where(ng["vehicle_id"] == vid).idxmin()
    t0 = ng.loc[i_min, "t"]
    m = (ng["vehicle_id"] == vid) & ng["t"].between(t0 - 8, t0 + 8)
    t = ng.loc[m, "t"] - t0
    ax[0, c].plot(t, ng.loc[m, "v"], color="0.6", lw=2, label="raw")
    for s in SIGMAS:
        ax[0, c].plot(t, sm[s].loc[m, "v_s"], label=f"sigma {s} s")
        ax[1, c].plot(t, sm[s].loc[m, "a_s"], label=f"sigma {s} s")
    ax[1, c].axhline(-3.5, color="red", ls="--", lw=1)
    ax[0, c].set_title(vid); ax[0, c].set_ylabel("speed [m/s]")
    ax[1, c].set_ylabel("accel [m/s2]"); ax[1, c].set_xlabel("time from strongest braking [s]")
    ax[0, c].legend(fontsize=7)
fig.tight_layout()
fig.savefig(PLOT_DIR / "ngsim_clean_braking_examples.png", dpi=120)
print("plot saved:", PLOT_DIR / "ngsim_clean_braking_examples.png")