import numpy as np
import pandas as pd
from pathlib import Path
import pipeline.harmonise as hm

OUT = Path("data/processed/stage1_8")
OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 180)

hz = pd.read_parquet("data/processed/stage1_7/clips_100hz.parquet")
scen = pd.read_parquet("data/processed/stage1_6/scenarios.parquet")
scen = scen[scen["status"] == "accepted"].set_index("scenario_id")
hz["source"] = hz["scenario_id"].map(scen["source"])

# ---------- 1. road frame + frame check (robust: middle y of each lane over the whole clip)
hz, origin = hm.road_frame(hz)
med = hz.groupby(["scenario_id", "lane"])["y"].median().reset_index()
slope = med.groupby("scenario_id").apply(lambda g: np.polyfit(g["lane"], g["y"], 1)[0] if len(g) > 1 else np.nan)
start = hz[(hz["role"] == "ego") & np.isclose(hz["tau"], -2.0)]
print("===== 1. ROAD FRAME =====")
print("scenarios where y grows with lane number:", int((slope > 0).sum()), "| does not:", int((slope < 0).sum()),
      "| only one lane:", int(slope.isna().sum()))
print("ego start position, largest |x| and |y| (must be 0):", start["x"].abs().max(), start["y"].abs().max())
hz.drop(columns="source").to_parquet(OUT / "clips_road.parquet", index=False)
origin.to_parquet(OUT / "frame_origin.parquet")

# ---------- 2. observations, in chunks of 100 scenarios (keeps memory low)
ids = hz["scenario_id"].unique()
obs = pd.concat([hm.observe(hz[hz["scenario_id"].isin(ids[i:i + 100])]) for i in range(0, len(ids), 100)],
                ignore_index=True)
obs["source"] = obs["scenario_id"].map(scen["source"])
nobs = hm.normalise(obs)
obs.to_parquet(OUT / "obs_raw.parquet", index=False)
nobs.to_parquet(OUT / "obs_norm.parquet", index=False)
print(f"\n===== 2. OBSERVATIONS: {len(obs):,} rows x {len(hm.FEATURES)} features =====")

# ---------- 3. bounds coverage: how many raw values fall outside the fixed bounds?
print("\n===== 3. SHARE OF VALUES OUTSIDE THE FIXED BOUNDS (%), real cars only =====")
rows = []
for base, (lo, hi) in hm.BOUNDS.items():
    cols = [f for f in hm.FEATURES if f.split("_")[-1] == base]
    for src, d in obs.groupby("source"):
        vals = pd.concat([d.loc[d[c.rsplit("_", 1)[0] + "_id"] != "", c] if "_" in c else d[c] for c in cols])
        rows.append({"feature": base, "bounds": f"{lo:g} .. {hi:g}", "source": src,
                     "outside %": round(100 * ((vals < lo) | (vals > hi)).mean(), 4)})
print(pd.DataFrame(rows).pivot(index=["feature", "bounds"], columns="source", values="outside %").to_string())

# ---------- 4. slots: how often filled, and is the hazard car in the right slot?
print("\n===== 4. SLOTS: share of time steps with a real car (%) =====")
print(pd.DataFrame({s: obs.groupby("source")[f"{s}_id"].apply(lambda v: round(100 * (v != "").mean(), 1))
                    for s in hm.SLOTS}).to_string())
chk = obs.merge(scen[["type", "hazard_vehicle"]], left_on="scenario_id", right_index=True)
b = chk[(chk["type"] == "hard_braking") & np.isclose(chk["tau"], 0.0)]
c = chk[(chk["type"] == "cut_in") & np.isclose(chk["tau"], 0.5)]
print("braking, at the onset: hazard car is in slot same_ahead:", f"{100 * (b['same_ahead_id'] == b['hazard_vehicle']).mean():.1f}%")
print("cut-in, 0.5 s after entry: hazard car is in slot same_ahead:", f"{100 * (c['same_ahead_id'] == c['hazard_vehicle']).mean():.1f}%")
print("cut-in at onset, TTC in slot same_ahead below 10 s:", f"{100 * (chk[(chk['type'] == 'cut_in') & np.isclose(chk['tau'], 0.0)]['same_ahead_ttc'] < 10).mean():.1f}%")

# ---------- 5. the finishing condition: the same normalised number = the same real speed
print("\n===== 5. SAME NUMBER, SAME MEANING =====")
lo, hi = hm.BOUNDS["vx"]
print("fixed bounds  -> normalised speed -1 / -0.5 / 0 / 0.5 / 1 means, in BOTH datasets:",
      [lo + (n + 1) * (hi - lo) / 2 for n in (-1, -0.5, 0, 0.5, 1)], "m/s")
z = obs.groupby("source")["vx"].agg(["mean", "std"]).round(2)
print("for comparison, per-dataset scaling (z-score) would make '0' and '+1' mean:")
for src, r in z.iterrows():
    print(f"   {src:6}: 0 -> {r['mean']:.1f} m/s, +1 -> {r['mean'] + r['std']:.1f} m/s")
back = hm.denormalise(nobs)
inside = pd.concat([(obs[f] >= hm.bounds_of(f)[0]) & (obs[f] <= hm.bounds_of(f)[1]) for f in hm.FEATURES], axis=1).all(axis=1)
err = max((back.loc[inside, f] - obs.loc[inside, f]).abs().max() for f in hm.FEATURES)
print(f"round trip real -> normalised -> real, largest error: {err:.6f}")