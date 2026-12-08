import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from pipeline.geometry import add_leader_geometry
from pipeline.smooth import near_flag

IN = Path("data/processed/stage1_3")
OUT = Path("data/processed/stage1_4")
PLOT_DIR = Path("results/stage1")
(OUT / "highd").mkdir(parents=True, exist_ok=True)
BINS = np.arange(0, 10.01, 0.1)


def summarise(df, name):
    has = df["v_lead"].notna()
    fin = np.isfinite(df["ttc"])
    bad = (df["glitch"] | df["glitch_lead"].fillna(False).astype(bool)).to_numpy()
    zone = near_flag(bad, df, 3.0)                       # glitch of EITHER car within 3 s
    low = (fin & (df["ttc"] < 1.5)).to_numpy()
    return {
        "data": name,
        "rows": len(df),
        "with_leader_%": round(100 * has.mean(), 1),
        "leader_missing": int((df["preceding_id"].notna() & ~has).sum()),
        "overlap_rows": int((has & (df["gap"] <= 0)).sum()),
        "sign_rule_violations": int(((df["ttc"] <= 0) | (fin & (df["closing"] <= 0))).sum()),
        "gap_p1_m": round(df["gap"].quantile(0.01), 1),
        "frames_ttc<1.5": int(low.sum()),
        "vehicles_ttc<1.5_clean": df.loc[low & ~zone, "vehicle_id"].nunique(),
        "vehicles_ttc<1.5_near_glitch": df.loc[low & zone, "vehicle_id"].nunique(),
    }


rows = []
hist = {"ngsim": np.zeros(len(BINS) - 1), "highd": np.zeros(len(BINS) - 1)}

# ---------- NGSIM
ng = add_leader_geometry(pd.read_parquet(IN / "ngsim_smooth.parquet"))
ng.to_parquet(OUT / "ngsim_geometry.parquet", index=False)
for loc, part in ng.groupby("location", sort=False):
    rows.append(summarise(part, f"ngsim {loc}"))
hist["ngsim"] += np.histogram(ng["ttc"][np.isfinite(ng["ttc"])], BINS)[0]
print("NGSIM done")

# ---------- highD, one recording at a time
for f in sorted((IN / "highd").glob("highd_*.parquet")):
    hd = add_leader_geometry(pd.read_parquet(f))
    hd.to_parquet(OUT / "highd" / f.name, index=False)
    rows.append(summarise(hd, f.stem))
    hist["highd"] += np.histogram(hd["ttc"][np.isfinite(hd["ttc"])], BINS)[0]
    print(f"{f.stem} done", end="\r")

s = pd.DataFrame(rows)
s.to_csv(PLOT_DIR / "geometry_summary.csv", index=False)
print("\n", s.head(2).to_string(index=False))
h = s[s["data"].str.startswith("highd")]
print("\n===== highD TOTALS =====")
print(h[["rows", "leader_missing", "overlap_rows", "sign_rule_violations", "frames_ttc<1.5",
         "vehicles_ttc<1.5_clean", "vehicles_ttc<1.5_near_glitch"]].sum().to_string())
print("highD recordings with overlaps:",
      h.loc[h["overlap_rows"] > 0, ["data", "overlap_rows"]].values.tolist())

# ---------- plot: how often each TTC value occurs
fig, ax = plt.subplots(figsize=(9, 4))
centres = (BINS[:-1] + BINS[1:]) / 2
for k in ["ngsim", "highd"]:
    ax.semilogy(centres, hist[k] / hist[k].sum(), lw=2, label=k)
ax.axvline(1.5, color="red", ls="--", lw=1, label="1.5 s threshold")
ax.set_xlabel("TTC [s] (only frames where closing)"); ax.set_ylabel("share of frames (log)")
ax.set_title("Distribution of time-to-collision, 0-10 s")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(PLOT_DIR / "geometry_ttc_distribution.png", dpi=120)
print("plot saved:", PLOT_DIR / "geometry_ttc_distribution.png")