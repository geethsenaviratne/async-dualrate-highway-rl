import numpy as np
import pandas as pd
from pathlib import Path
import pipeline.upsample as up

IN = Path("data/processed/stage1_4")
OUT = Path("data/processed/stage1_7")
PLOT_DIR = Path("results/stage1")
OUT.mkdir(parents=True, exist_ok=True)

scen = pd.read_parquet("data/processed/stage1_6/scenarios.parquet")
scen = scen[scen["status"] == "accepted"]
clips = pd.read_parquet("data/processed/stage1_6/clips.parquet")
vids = sorted(clips["vehicle_id"].unique())
print(f"{len(scen)} scenarios, {len(vids)} cars to upsample")

files = [IN / "ngsim_geometry.parquet"] + sorted((IN / "highd").glob("highd_*.parquet"))
out, qc = [], []
for f in files:
    traj = pd.read_parquet(f, columns=["source", "recording_id", "vehicle_id", "t", "x", "y"],
                           filters=[("vehicle_id", "in", vids)])
    if traj.empty:
        continue
    sm = up.smooth_positions(traj, traj["source"].iloc[0])
    for _, s in scen[scen["recording_id"].isin(traj["recording_id"].unique())].iterrows():
        r, q = up.upsample_scenario(clips[clips["scenario_id"] == s["scenario_id"]], s, sm)
        out += r; qc += q
    print(f"{f.stem} done", end="\r")

hz = pd.concat(out, ignore_index=True)
for c in ["x", "y", "vx", "vy", "speed", "heading", "ax", "ay", "length", "width"]:
    hz[c] = hz[c].astype("float32")                      # halves the file size, precision is still < 1 mm
hz.to_parquet(OUT / "clips_100hz.parquet", index=False)
qc = pd.DataFrame(qc)
qc.to_csv(PLOT_DIR / "upsample_qc.csv", index=False)

print(f"\n\nclips_100hz: {len(hz):,} rows, {hz['scenario_id'].nunique()} scenarios -> {OUT / 'clips_100hz.parquet'}")
print("cars dropped (fewer than", up.MIN_POINTS, "recorded points):", int(qc["dropped"].sum()))

print("\n===== FIXED LENGTH: 100 Hz points for ego and hazard car (must be 501) =====")
main = hz[hz["role"].isin(["ego", "hazard"])].groupby(["scenario_id", "role"]).size()
print("min", main.min(), "| max", main.max(), "| tau", hz["tau"].min(), "to", hz["tau"].max())

k = qc[~qc["dropped"]]
print("\n===== QUALITY CHECK: spline vs linear interpolation (all cars) =====")
tab = k.groupby("source")[["linear_peak_a", "spline_peak_a", "linear_peak_j", "spline_peak_j"]]
print(pd.concat({"median": tab.median(), "95th percentile": tab.quantile(0.95)}, axis=1).round(1).to_string())

print("\n===== AGREEMENT with step 1.3 (ego and hazard car), median and 95th percentile =====")
e = k[k["role"].isin(["ego", "hazard"])].groupby("source")[["rmse_a_vs_step13", "rmse_speed_vs_step13"]]
print(pd.concat({"median": e.median(), "95th percentile": e.quantile(0.95)}, axis=1).round(3).to_string())

print(f"\n===== FRICTION FLAG: cars whose total acceleration goes above mu*g = {up.MU * up.G:.2f} m/s2 =====")
k = k.assign(over=k["peak_total_a"] > up.MU * up.G)
print(pd.crosstab(k["source"], [k["role"], k["over"]]).to_string())