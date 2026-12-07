import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from pipeline.load_highd import load_highd, HIGHD_DIR

OUT_DIR = Path("data/processed/highd")
PLOT_DIR = Path("results/stage1")
OUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

recs = sorted(int(p.name[:2]) for p in HIGHD_DIR.glob("*_tracks.csv"))
print("recordings found:", len(recs))

summary = []
for rec in recs:
    df = load_highd(rec)

    rmeta = pd.read_csv(HIGHD_DIR / f"{rec:02d}_recordingMeta.csv").iloc[0]
    tmeta = pd.read_csv(HIGHD_DIR / f"{rec:02d}_tracksMeta.csv", usecols=["id", "drivingDirection"])
    n_lanes = {1: len(str(rmeta["upperLaneMarkings"]).split(";")) - 1,   # lanes = markings - 1
               2: len(str(rmeta["lowerLaneMarkings"]).split(";")) - 1}
    direction = df["vehicle_id"].str.split("_").str[-1].astype(int).map(
        tmeta.set_index("id")["drivingDirection"])
    max_lane = direction.map(n_lanes)

    g = df.groupby("vehicle_id")
    summary.append({
        "rec": rec,
        "location": df["location"].iloc[0],
        "vehicles": df["vehicle_id"].nunique(),
        "rows": len(df),
        "neg_speed": int((df["v"] < -0.5).sum()),                                  # beyond jitter
        "backwards": int((g["x"].diff() < -0.5).sum()),
        "bad_dt": int((g["t"].diff().dropna().round(3) != 0.04).sum()),
        "dups": int(df.duplicated(["vehicle_id", "frame"]).sum()),
        "off_road": int(((df["lane"] < 1) | (df["lane"] > max_lane)).sum()),
        "min_a_raw": round(df["a_raw"].min(), 2),
        "frames_a_le_-3.5": int((df["a_raw"] <= -3.5).sum()),   # yield preview only
    })
    df.to_parquet(OUT_DIR / f"highd_{rec:02d}.parquet", index=False)
    print(f"rec {rec:02d} done", end="\r")

s = pd.DataFrame(summary)
print("\n", s.to_string(index=False))
s.to_csv(PLOT_DIR / "highd_summary.csv", index=False)

print("\n===== TOTALS =====")
print("vehicles:", s["vehicles"].sum(), "| rows:", s["rows"].sum())
print("problems (should all be 0):",
      s[["neg_speed", "backwards", "bad_dt", "dups", "off_road"]].sum().to_dict())
print("recordings per location:\n", s.groupby("location").size())
print("recordings with any frame a_raw <= -3.5:", (s["frames_a_le_-3.5"] > 0).sum())

# --- plot recording 01, same layout as the NGSIM check ---
df = pd.read_parquet(OUT_DIR / "highd_01.parquet")
vid = df.loc[df["a_raw"].idxmin(), "vehicle_id"]
car = df[df["vehicle_id"] == vid]
fig, ax = plt.subplots(4, 1, figsize=(9, 10))
ax[0].plot(car["t"], car["x"]);      ax[0].set_ylabel("x [m]")
ax[1].plot(car["t"], car["v"]);      ax[1].set_ylabel("v [m/s]")
ax[2].plot(car["t"], car["a_raw"]);  ax[2].set_ylabel("a_raw [m/s2]")
ax[2].set_xlabel("t [s]")
for lane, grp in df.groupby("lane"):
    ax[3].hist(grp["y"], bins=200, alpha=0.6, label=f"lane {lane}")
ax[3].set_xlabel("y [m] (lateral, from median side)"); ax[3].legend(fontsize=7)
fig.suptitle(f"highD recording 01: vehicle {vid}")
fig.tight_layout()
fig.savefig(PLOT_DIR / "highd_01_check.png", dpi=120)
print("plot saved:", PLOT_DIR / "highd_01_check.png")