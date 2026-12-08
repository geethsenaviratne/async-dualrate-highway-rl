import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from pipeline.geometry import add_leader_geometry

PLOT_DIR = Path("results/stage1")
df = add_leader_geometry(pd.read_parquet("data/processed/stage1_3/highd/highd_01.parquet"))

# ---------- 1. sign-rule checks
has = df["v_lead"].notna()
fin = np.isfinite(df["ttc"])
print("rows:", len(df), "| with a leader:", int(has.sum()),
      "| leader id given but leader not found:", int((df["preceding_id"].notna() & ~has).sum()))
print("overlapping boxes (gap <= 0):", int((has & (df["gap"] <= 0)).sum()))
print("finite TTC rows:", int(fin.sum()),
      "| finite TTC <= 0:", int((df.loc[fin, "ttc"] <= 0).sum()),
      "| finite TTC while NOT closing:", int((fin & (df["closing"] <= 0)).sum()))
print("gap [m] percentiles 1/50/99:", df["gap"].quantile([0.01, 0.5, 0.99]).round(1).tolist())

# ---------- 2. compare with highD's own dhw and ttc
raw = pd.read_csv("data/raw/highd/01_tracks.csv", usecols=["frame", "id", "dhw", "ttc"])
raw["vehicle_id"] = "highd_01_" + raw["id"].astype(str)
m = df.merge(raw.drop(columns="id").rename(columns={"ttc": "ttc_highd"}),
             on=["vehicle_id", "frame"])
ok = m["gap"].notna() & (m["dhw"] > 0)
print("\nWhich definition of highD's dhw matches? (median |difference| in m)")
print("  dhw = our gap (bumper to bumper):   ",
      round((m.loc[ok, "dhw"] - m.loc[ok, "gap"]).abs().median(), 3))
print("  dhw = gap + leader length (front to front):",
      round((m.loc[ok, "dhw"] - m.loc[ok, "gap"] - m.loc[ok, "len_lead"]).abs().median(), 3))
print("  dhw = gap + both half lengths (centre to centre):",
      round((m.loc[ok, "dhw"] - m.loc[ok, "gap"]
             - (m.loc[ok, "len_lead"] + m.loc[ok, "length"]) / 2).abs().median(), 3))

both = (m["ttc_highd"] > 0) & np.isfinite(m["ttc"]) & (m["ttc"] < 10)
rel = ((m.loc[both, "ttc"] - m.loc[both, "ttc_highd"]) / m.loc[both, "ttc_highd"]).abs()
print(f"\nTTC < 10 s in both: {int(both.sum())} rows | median relative difference: {rel.median():.1%}")
print("highD has TTC but ours is inf:", int(((m["ttc_highd"] > 0) & ~np.isfinite(m["ttc"])).sum()),
      "| ours < 10 s but highD has none:",
      int(((m["ttc_highd"] <= 0) & np.isfinite(m["ttc"]) & (m["ttc"] < 10)).sum()))

# ---------- 3. plot the vehicle with the lowest TTC
i = m["ttc"].where(np.isfinite(m["ttc"])).idxmin()
vid, t0 = m.loc[i, "vehicle_id"], m.loc[i, "t"]
c = m[(m["vehicle_id"] == vid) & m["t"].between(t0 - 8, t0 + 8)]
t = c["t"] - t0
fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
ax[0].plot(t, c["gap"], lw=2, label="our gap (bumper to bumper)")
ax[0].plot(t, c["dhw"], "--", label="highD dhw")
ax[0].set_ylabel("distance [m]"); ax[0].legend(fontsize=8)
ax[1].plot(t, c["closing"], lw=2); ax[1].axhline(0, color="0.5", lw=1)
ax[1].set_ylabel("closing speed [m/s]")
ax[2].plot(t, c["ttc"].clip(upper=15), lw=2, label="our TTC")
ax[2].plot(t, c["ttc_highd"].where(c["ttc_highd"] > 0).clip(upper=15), "--", label="highD TTC")
ax[2].axhline(1.5, color="red", ls="--", lw=1, label="1.5 s cut-in threshold")
ax[2].set_ylabel("TTC [s] (clipped at 15)"); ax[2].set_xlabel("time from lowest TTC [s]")
ax[2].legend(fontsize=8)
fig.suptitle(f"highD 01: {vid}, lowest TTC {m.loc[i, 'ttc']:.2f} s")
fig.tight_layout()
fig.savefig(PLOT_DIR / "geometry_check_highd01.png", dpi=120)
print("plot saved:", PLOT_DIR / "geometry_check_highd01.png")