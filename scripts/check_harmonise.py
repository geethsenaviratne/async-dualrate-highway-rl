import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import pipeline.harmonise as hm

PLOT_DIR = Path("results/stage1")
obs = pd.read_parquet("data/processed/stage1_8/obs_raw.parquet")
nobs = pd.read_parquet("data/processed/stage1_8/obs_norm.parquet")
scen = pd.read_parquet("data/processed/stage1_6/scenarios.parquet")
scen = scen[scen["status"] == "accepted"].set_index("scenario_id")
nobs["source"] = nobs["scenario_id"].map(scen["source"])

s = scen[(scen["type"] == "cut_in") & (scen["source"] == "highd")].sample(1, random_state=3).iloc[0]
sid = s.name
road = pd.read_parquet("data/processed/stage1_8/clips_road.parquet", filters=[("scenario_id", "==", sid)])
o = obs[obs["scenario_id"] == sid].sort_values("tau")

fig, ax = plt.subplots(1, 3, figsize=(19, 4.8))

# 1. normalised ego speed of both datasets on ONE scale (top axis = real speed)
lo, hi = hm.BOUNDS["vx"]
bins = np.linspace(-1, 1, 81)
for src, col in [("ngsim", "C1"), ("highd", "C0")]:
    ax[0].hist(nobs.loc[nobs["source"] == src, "vx"], bins=bins, alpha=0.6, density=True, color=col, label=src)
top = ax[0].secondary_xaxis("top", functions=(lambda n: lo + (n + 1) * (hi - lo) / 2,
                                               lambda v: 2 * (v - lo) / (hi - lo) - 1))
top.set_xlabel("real speed [m/s]")
ax[0].set_xlabel("normalised ego speed (fixed bounds 0-50 m/s)"); ax[0].set_ylabel("share of time steps")
ax[0].legend(); ax[0].set_title("Both datasets on one fixed scale", fontsize=10)

# 2. the scene 0.5 s after the cut-in, with the slot names
t = 0.5
snap = road[np.isclose(road["tau"], t)]
row = o[np.isclose(o["tau"], t)].iloc[0]
names = {row[f"{sl}_id"]: sl for sl in hm.SLOTS if row[f"{sl}_id"]}
for _, v in snap.iterrows():
    col = {"ego": "C0", "hazard": "C3"}.get(v["role"], "0.6")
    ax[1].add_patch(plt.Rectangle((v["x"] - v["length"] / 2, v["y"] - v["width"] / 2),
                                  v["length"], v["width"], color=col, alpha=0.85))
    label = "ego" if v["role"] == "ego" else names.get(v["vehicle_id"], "")
    if label:
        ax[1].text(v["x"], v["y"] - v["width"] / 2 - 0.5, label, ha="center", fontsize=8)
ego = snap[snap["role"] == "ego"].iloc[0]
ax[1].set_xlim(ego["x"] - 110, ego["x"] + 110); ax[1].set_ylim(snap["y"].min() - 4, snap["y"].max() + 4)
ax[1].invert_yaxis()                                   # driver's right side drawn below, as seen from above
ax[1].set_xlabel("x in the road frame [m]"); ax[1].set_ylabel("y [m] (down = driver's right)")
ax[1].set_title(f"{sid}: 0.5 s after the cut-in (red = hazard)", fontsize=10)

# 3. what the AI sees about the car ahead over the 5 s
a = ax[2]
a.plot(o["tau"], o["same_ahead_dx"], color="C0", lw=2, label="same_ahead: distance ahead [m]")
a.fill_between(o["tau"], 0, 100, where=(o["same_ahead_id"] == s["hazard_vehicle"]).to_numpy(),
               color="C3", alpha=0.08, label="slot holds the hazard car")
b = a.twinx()
b.plot(o["tau"], o["same_ahead_ttc"], color="C3", lw=1.5, label="same_ahead: TTC [s]")
b.set_ylim(0, 10.5); b.set_ylabel("TTC [s] (10 = not closing)")
a.axvline(0, color="0.4", ls=":", lw=1); a.set_ylim(0, 100)
a.set_xlabel("time from onset [s]"); a.set_ylabel("distance to the car ahead [m]")
h1, l1 = a.get_legend_handles_labels(); h2, l2 = b.get_legend_handles_labels()
a.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")
a.set_title("What the AI sees about the car ahead", fontsize=10)

fig.tight_layout()
fig.savefig(PLOT_DIR / "harmonise_examples.png", dpi=120)
print("plot saved:", PLOT_DIR / "harmonise_examples.png")