import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from pipeline.smooth import add_kinematics, near_flag, SIGMA_S

IN_NG = Path("data/processed/ngsim_common.parquet")
IN_HD = Path("data/processed/highd")
OUT = Path("data/processed/stage1_3")
PLOT_DIR = Path("results/stage1")
(OUT / "highd").mkdir(parents=True, exist_ok=True)
BINS = np.arange(-12, 12.01, 0.1)


def summarise(df, name):
    zone = near_flag(df["glitch"].to_numpy(), df, 3.0)
    hard = (df["a_s"] <= -3.5).to_numpy()
    row = {
        "data": name,
        "vehicles": df["vehicle_id"].nunique(),
        "glitch_frames": int(df["glitch"].sum()),
        "glitch_vehicles": df.loc[df["glitch"], "vehicle_id"].nunique(),
        "hard_vehicles_near_glitch": df.loc[hard & zone, "vehicle_id"].nunique(),
        "hard_vehicles_clean": df.loc[hard & ~zone, "vehicle_id"].nunique(),
        "a_s_1st_pct": round(df["a_s"].quantile(0.01), 2),
    }
    a_clean = df["a_s"].where(~zone)
    i_min = a_clean.idxmin()                       # hardest clean braking in this table
    return row, (a_clean[i_min], df.loc[i_min, "vehicle_id"], df.loc[i_min, "t"])


hist = {k: np.zeros(len(BINS) - 1) for k in ["ng_raw", "ng_s", "hd_raw", "hd_s"]}
rows, hardest = [], {}

# ---------- NGSIM
ng = add_kinematics(pd.read_parquet(IN_NG))
ng.to_parquet(OUT / "ngsim_smooth.parquet", index=False)
for loc, part in ng.groupby("location", sort=False):
    row, h = summarise(part, f"ngsim {loc}")
    rows.append(row)
    if "ngsim" not in hardest or h[0] < hardest["ngsim"][0]:
        hardest["ngsim"] = h
hist["ng_raw"] += np.histogram(ng["a_raw"], BINS)[0]
hist["ng_s"] += np.histogram(ng["a_s"].dropna(), BINS)[0]
print("NGSIM done")

# ---------- highD, one recording at a time
for f in sorted(IN_HD.glob("highd_*.parquet")):
    hd = add_kinematics(pd.read_parquet(f))
    hd.to_parquet(OUT / "highd" / f.name, index=False)
    row, h = summarise(hd, f.stem)
    rows.append(row)
    if "highd" not in hardest or h[0] < hardest["highd"][0]:
        hardest["highd"] = h + (f.name,)
    hist["hd_raw"] += np.histogram(hd["a_raw"], BINS)[0]
    hist["hd_s"] += np.histogram(hd["a_s"].dropna(), BINS)[0]
    print(f"{f.stem} done", end="\r")

s = pd.DataFrame(rows)
s.to_csv(PLOT_DIR / "smoothing_summary.csv", index=False)
print("\n", s.head(2).to_string(index=False))
hd_rows = s[s["data"].str.startswith("highd")]
print("\n===== highD TOTALS =====")
print(hd_rows[["vehicles", "glitch_frames", "glitch_vehicles",
               "hard_vehicles_near_glitch", "hard_vehicles_clean"]].sum().to_string())
print("\nhighD recordings with clean hard braking:",
      hd_rows.loc[hd_rows["hard_vehicles_clean"] > 0, "data"].tolist())
print("highD recordings with glitches:",
      hd_rows.loc[hd_rows["glitch_frames"] > 0, ["data", "glitch_frames"]].values.tolist())
print("sigma used:", SIGMA_S)

# ---------- plot: raw vs smoothed acceleration
fig, ax = plt.subplots(2, 2, figsize=(13, 8))
hd_one = pd.read_parquet(OUT / "highd" / hardest["highd"][3])
for c, (name, df) in enumerate([("NGSIM", ng), ("highD", hd_one)]):
    _, vid, t0 = hardest[name.lower()][:3]
    m = (df["vehicle_id"] == vid) & df["t"].between(t0 - 8, t0 + 8)
    t = df.loc[m, "t"] - t0
    ax[0, c].plot(t, df.loc[m, "a_raw"], color="0.6", lw=1.5, label="dataset a_raw")
    ax[0, c].plot(t, df.loc[m, "a_s"], color="C0", lw=2,
                  label=f"a_s (sigma {SIGMA_S[name.lower()]} s)")
    ax[0, c].axhline(-3.5, color="red", ls="--", lw=1, label="-3.5 threshold")
    ax[0, c].set_title(f"{name}: hardest clean braking, {vid}")
    ax[0, c].set_xlabel("time from strongest braking [s]"); ax[0, c].set_ylabel("accel [m/s2]")
    ax[0, c].legend(fontsize=8)
    key = "ng" if name == "NGSIM" else "hd"
    centres = (BINS[:-1] + BINS[1:]) / 2
    ax[1, c].semilogy(centres, hist[f"{key}_raw"] + 1, color="0.6", label="dataset a_raw")
    ax[1, c].semilogy(centres, hist[f"{key}_s"] + 1, color="C0", label="a_s")
    ax[1, c].axvline(-3.5, color="red", ls="--", lw=1)
    ax[1, c].set_title(f"{name}: distribution of acceleration (all frames)")
    ax[1, c].set_xlabel("accel [m/s2]"); ax[1, c].set_ylabel("frames (log scale)")
    ax[1, c].legend(fontsize=8)
fig.tight_layout()
fig.savefig(PLOT_DIR / "smoothing_raw_vs_smoothed.png", dpi=120)
print("plot saved:", PLOT_DIR / "smoothing_raw_vs_smoothed.png")