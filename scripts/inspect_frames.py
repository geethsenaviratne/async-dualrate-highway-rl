import numpy as np
import pandas as pd
import pipeline.windows as wn

pd.set_option("display.width", 180)
hz = pd.read_parquet("data/processed/stage1_7/clips_100hz.parquet")
scen = pd.read_parquet("data/processed/stage1_6/scenarios.parquet")
scen = scen[scen["status"] == "accepted"].set_index("scenario_id")

# group = NGSIM, highD direction 1, highD direction 2 (from the ego's driving direction)
dmap = wn.direction_map(scen["ego_vehicle"].unique(), wn.highd_directions())
scen["group"] = [("highD dir " + str(dmap[e])) if src == "highd" else "NGSIM"
                 for e, src in zip(scen["ego_vehicle"], scen["source"])]
hz["group"] = hz["scenario_id"].map(scen["group"])
print("scenarios per group:", scen["group"].value_counts().to_dict())

# ---------- 1. which way does y grow? slope of y against lane number, all cars at the onset
snap = hz[hz["tau"] == 0]
def slope(g):
    return np.polyfit(g["lane"], g["y"], 1)[0] if g["lane"].nunique() > 1 else np.nan
sl = snap.groupby("scenario_id").apply(slope).rename("slope").to_frame().join(scen["group"])
sl["y grows with lane number"] = np.where(sl["slope"] > 0, "yes", "no")
print("\n===== 1. DOES y GROW TOWARDS HIGHER LANE NUMBERS? (scenarios) =====")
print(pd.crosstab(sl["group"], sl["y grows with lane number"]).to_string())
print("lane width estimate |slope| [m], median per group:",
      sl.assign(w=sl["slope"].abs()).groupby("group")["w"].median().round(2).to_dict())

# ---------- 2. driving direction: vx and heading of every car
print("\n===== 2. DRIVING DIRECTION (all cars, all 100 Hz rows) =====")
print(hz.assign(forward=hz["vx"] > 0).groupby("group")["forward"].mean().round(4).rename("share with vx > 0").to_string())
print(hz.groupby("group")["heading"].describe(percentiles=[0.01, 0.5, 0.99])[["1%", "50%", "99%"]]
      .round(3).rename(columns=lambda c: "heading " + c + " [rad]").to_string())

# ---------- 3. ranges: ego state and other cars relative to the ego
q = [0.001, 0.01, 0.5, 0.99, 0.999]
ego = hz[hz["role"] == "ego"].copy()
ego["r"] = ego.groupby("scenario_id")["heading"].transform(lambda h: np.gradient(np.unwrap(h), 0.01))
print("\n===== 3a. EGO STATE: percentiles 0.1 / 1 / 50 / 99 / 99.9 % and max |value| =====")
for c, unit in [("speed", "m/s"), ("vy", "m/s"), ("ax", "m/s2"), ("ay", "m/s2"), ("r", "rad/s")]:
    for g, d in ego.groupby("group"):
        p = d[c].quantile(q).round(2).tolist()
        print(f"{c:>5} [{unit:5}] {g:15} {p}   max|{c}| = {d[c].abs().max():.2f}")

e = ego[["scenario_id", "tau", "x", "y", "vx", "vy"]].rename(columns=lambda c: c + "_ego" if c in "x y vx vy".split() else c)
o = hz[hz["role"] != "ego"].merge(e, on=["scenario_id", "tau"])
o["dx"], o["dy"] = o["x"] - o["x_ego"], o["y"] - o["y_ego"]
o["dvx"], o["dvy"] = o["vx"] - o["vx_ego"], o["vy"] - o["vy_ego"]
print("\n===== 3b. OTHER CARS relative to the ego: percentiles 0.1 / 1 / 50 / 99 / 99.9 % =====")
for c in ["dx", "dy", "dvx", "dvy"]:
    for g, d in o.groupby("group"):
        print(f"{c:>4} {g:15} {d[c].quantile(q).round(2).tolist()}")