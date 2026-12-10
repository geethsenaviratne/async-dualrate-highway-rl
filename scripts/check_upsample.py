import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PLOT_DIR = Path("results/stage1")
scen = pd.read_parquet("data/processed/stage1_6/scenarios.parquet")
ok = scen[scen["status"] == "accepted"]
picks = [ok[(ok["type"] == "hard_braking") & (ok["source"] == "ngsim")].sample(1, random_state=2).iloc[0],
         ok[(ok["type"] == "cut_in") & (ok["source"] == "highd")].sample(1, random_state=2).iloc[0]]
ids = [p["scenario_id"] for p in picks]
nat = pd.read_parquet("data/processed/stage1_6/clips.parquet", filters=[("scenario_id", "in", ids)])
hz = pd.read_parquet("data/processed/stage1_7/clips_100hz.parquet", filters=[("scenario_id", "in", ids)])

fig, ax = plt.subplots(3, 2, figsize=(15, 10), sharex=True)
for col, s in enumerate(picks):
    n = nat[(nat["scenario_id"] == s["scenario_id"]) & (nat["role"] == "hazard")].sort_values("tau")
    h = hz[(hz["scenario_id"] == s["scenario_id"]) & (hz["role"] == "hazard")].sort_values("tau")
    xl = np.interp(h["tau"], n["tau"], n["x"])
    al = np.gradient(np.gradient(xl, 0.01), 0.01)
    ax[0, col].plot(n["tau"], n["v_s"], "k.", ms=5, label="recorded (step 1.3 v_s)")
    ax[0, col].plot(h["tau"], h["speed"], color="C0", lw=2, label="spline 100 Hz")
    ax[0, col].set_ylabel("speed [m/s]")
    ax[1, col].plot(h["tau"], al, color="0.8", lw=0.8, label="linear 100 Hz")
    ax[1, col].plot(n["tau"], n["a_s"], "k.", ms=5, label="recorded (step 1.3 a_s)")
    ax[1, col].plot(h["tau"], h["ax"], color="C0", lw=2, label="spline 100 Hz")
    ax[1, col].set_ylim(-10, 10); ax[1, col].set_ylabel("acceleration [m/s2] (cut at +-10)")
    ax[2, col].plot(n["tau"], n["y"], "k.", ms=5, label="recorded y (raw)")
    ax[2, col].plot(h["tau"], h["y"], color="C0", lw=2, label="spline 100 Hz")
    ax[2, col].set_ylabel("lateral position y [m]"); ax[2, col].set_xlabel("time from onset [s]")
    ax[0, col].set_title(f"{s['type']} · {s['source']} · hazard car {s['hazard_vehicle']}", fontsize=10)
    for a in ax[:, col]:
        a.axvline(0, color="0.4", ls=":", lw=1); a.legend(fontsize=8)
fig.tight_layout()
fig.savefig(PLOT_DIR / "upsample_examples.png", dpi=120)
print("plot saved:", PLOT_DIR / "upsample_examples.png")