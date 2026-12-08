import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.ndimage import maximum_filter1d
from pipeline.smooth import smooth_kinematics, flag_glitches, near_flag, _vehicle_blocks, DT

PLOT_DIR = Path("results/stage1")
SIGMA, PERSIST_S = 0.4, 0.3

ng = pd.read_parquet("data/processed/ngsim_common.parquet")
k = smooth_kinematics(ng, SIGMA)
from scipy.ndimage import gaussian_filter1d
x = ng["x"].to_numpy(dtype=float)
v_pos = np.full(len(x), np.nan)
for s, e in _vehicle_blocks(ng):
    if e - s >= 3:
        xs = gaussian_filter1d(x[s:e], SIGMA / DT["ngsim"], mode="nearest")
        v_pos[s:e] = np.gradient(xs, DT["ngsim"])        # speed implied by position alone

zone = near_flag(flag_glitches(ng), ng, 3.0)

# persistent: a_s <= -3.5 for every frame of a PERSIST_S window (max over window <= -3.5)
n = int(round(PERSIST_S / DT["ngsim"])) + 1
a = k["a_s"].to_numpy()
persist = np.zeros(len(a), dtype=bool)
for s, e in _vehicle_blocks(ng):
    persist[s:e] = maximum_filter1d(np.nan_to_num(a[s:e], nan=0.0), n, mode="nearest") <= -3.5

hard = a <= -3.5
for loc in ["us-101", "i-80"]:
    m = (ng["location"] == loc).to_numpy()
    print(f"{loc}: hard (any) {ng.loc[hard & m, 'vehicle_id'].nunique()} | "
          f"clean {ng.loc[hard & m & ~zone, 'vehicle_id'].nunique()} | "
          f"clean + persistent {ng.loc[persist & m & ~zone, 'vehicle_id'].nunique()}")

keep = persist & ~zone
pick = pd.Series(ng.loc[keep, "vehicle_id"].unique()).sample(6, random_state=1).tolist()
fig, ax = plt.subplots(2, 6, figsize=(26, 6.5))
for c, vid in enumerate(pick):
    i_min = k["a_s"].where(pd.Series(keep, index=ng.index) & (ng["vehicle_id"] == vid)).idxmin()
    t0 = ng.loc[i_min, "t"]
    m = (ng["vehicle_id"] == vid) & ng["t"].between(t0 - 8, t0 + 8)
    t = ng.loc[m, "t"] - t0
    ax[0, c].plot(t, ng.loc[m, "v"], color="0.6", lw=2, label="raw")
    ax[0, c].plot(t, k.loc[m, "v_s"], color="C0", label="sigma 0.4 s")
    ax[0, c].plot(t, v_pos[m.to_numpy()], color="C1", ls="--", label="from position x")
    ax[1, c].plot(t, k.loc[m, "a_s"], color="C0")
    ax[1, c].axhline(-3.5, color="red", ls="--", lw=1)
    ax[0, c].set_title(vid); ax[0, c].legend(fontsize=7)
    ax[0, c].set_ylabel("speed [m/s]"); ax[1, c].set_ylabel("accel [m/s2]")
    ax[1, c].set_xlabel("time from strongest braking [s]")
fig.tight_layout()
fig.savefig(PLOT_DIR / "ngsim_sigma04_examples.png", dpi=120)
print("plot saved:", PLOT_DIR / "ngsim_sigma04_examples.png")