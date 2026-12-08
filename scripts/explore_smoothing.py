import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from pipeline.smooth import smooth_kinematics

PLOT_DIR = Path("results/stage1")
SIGMAS = [0.25, 0.5, 1.0]          # seconds

ng = pd.read_parquet("data/processed/ngsim_common.parquet")
ng = ng[ng["location"] == "us-101"].reset_index(drop=True)
hd = pd.read_parquet("data/processed/highd/highd_12.parquet")

rows, sm = [], {}
for name, df in [("NGSIM us-101", ng), ("highD 12", hd)]:
    for s in SIGMAS:
        k = smooth_kinematics(df, s)
        sm[(name, s)] = k
        hard = k["a_s"] <= -3.5
        rows.append({
            "data": name, "sigma_s": s,
            "speed change RMS [m/s]": round(np.sqrt(((df["v"] - k["v_s"]) ** 2).mean()), 3),
            "a_s 1st pct": round(k["a_s"].quantile(0.01), 2),
            "frames a<=-3.5": int(hard.sum()),
            "vehicles a<=-3.5": df.loc[hard, "vehicle_id"].nunique(),
            "|jerk| 99th pct": round(k["j_s"].abs().quantile(0.99), 1),
            "RMS vs highD accel": (round(np.sqrt(((k["a_s"] - df["a_raw"]) ** 2).mean()), 3)
                                   if name.startswith("highD") else ""),
        })
    rows.append({"data": name, "sigma_s": "raw a_raw",
                 "frames a<=-3.5": int((df["a_raw"] <= -3.5).sum()),
                 "vehicles a<=-3.5": df.loc[df["a_raw"] <= -3.5, "vehicle_id"].nunique()})

print(pd.DataFrame(rows).fillna("").to_string(index=False))

# --- plot: hardest-braking vehicle (at sigma = 0.5) in each dataset, +-6 s around its minimum
fig, ax = plt.subplots(2, 2, figsize=(13, 7))
for col, (name, df) in enumerate([("NGSIM us-101", ng), ("highD 12", hd)]):
    i_min = sm[(name, 0.5)]["a_s"].idxmin()
    vid, t0 = df.loc[i_min, "vehicle_id"], df.loc[i_min, "t"]
    m = (df["vehicle_id"] == vid) & (df["t"].between(t0 - 6, t0 + 6))
    t = df.loc[m, "t"] - t0
    ax[0, col].plot(t, df.loc[m, "v"], color="0.6", lw=2, label="raw")
    ax[1, col].plot(t, df.loc[m, "a_raw"], color="0.6", lw=2, label="dataset a_raw")
    for s in SIGMAS:
        ax[0, col].plot(t, sm[(name, s)].loc[m, "v_s"], label=f"sigma {s} s")
        ax[1, col].plot(t, sm[(name, s)].loc[m, "a_s"], label=f"sigma {s} s")
    ax[1, col].axhline(-3.5, color="red", ls="--", lw=1, label="-3.5 threshold")
    ax[0, col].set_title(f"{name}: {vid}")
    ax[0, col].set_ylabel("speed [m/s]"); ax[1, col].set_ylabel("accel [m/s2]")
    ax[1, col].set_xlabel("time from strongest braking [s]")
    ax[0, col].legend(fontsize=7); ax[1, col].legend(fontsize=7)
fig.tight_layout()
fig.savefig(PLOT_DIR / "smoothing_sigma_compare.png", dpi=120)
print("plot saved:", PLOT_DIR / "smoothing_sigma_compare.png")