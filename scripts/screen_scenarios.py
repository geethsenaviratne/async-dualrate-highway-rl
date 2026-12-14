import numpy as np
import pandas as pd
from pathlib import Path

PLOT_DIR = Path("results/stage1")
MU_G = 0.8 * 9.81                      # proposal friction limit
VY_JUMP = 3.0                          # m/s   sideways speed above this = jump (normal lane change ~1 m/s)
pd.set_option("display.width", 180)

lib = pd.read_parquet("data/processed/stage1_9/scenario_library.parquet")
road = pd.read_parquet("data/processed/stage1_8/clips_road.parquet",
                       columns=["scenario_id", "vehicle_id", "role", "tau", "x", "y", "vx", "vy", "speed",
                                "length", "width"])
qc = pd.read_csv(PLOT_DIR / "upsample_qc.csv")
nat = pd.read_parquet("data/processed/stage1_6/clips.parquet", columns=["scenario_id", "vehicle_id", "role", "glitch"])

flags = []
# 1. too much acceleration (step 1.7 quality check)
f = qc[qc["peak_total_a"] > MU_G]
flags.append(f.assign(flag="acceleration > mu*g", value=f["peak_total_a"].round(1))[
    ["scenario_id", "vehicle_id", "role", "flag", "value"]])
# 2. speed glitch frames (step 1.3 flag)
g = nat[nat["glitch"]].groupby(["scenario_id", "vehicle_id", "role"]).size().rename("value").reset_index()
flags.append(g.assign(flag="glitch frames"))
# 3. sideways jump, driving backwards, too fast
car = road.groupby(["scenario_id", "vehicle_id", "role"]).agg(
    max_vy=("vy", lambda v: v.abs().max()), min_vx=("vx", "min"), max_speed=("speed", "max")).reset_index()
for name, cond, col in [("sideways jump (|vy| > 3 m/s)", car["max_vy"] > VY_JUMP, "max_vy"),
                        ("driving backwards (vx < -0.5)", car["min_vx"] < -0.5, "min_vx"),
                        ("faster than 50 m/s", car["max_speed"] > 50, "max_speed")]:
    flags.append(car[cond].assign(flag=name, value=car.loc[cond, col].round(2))[
        ["scenario_id", "vehicle_id", "role", "flag", "value"]])
# 4. box overlap: two cars on top of each other at the same moment
for sid, d in road.groupby("scenario_id", sort=False):
    a = d[["vehicle_id", "role", "tau", "x", "y", "length", "width"]]
    m = a.merge(a, on="tau", suffixes=("_1", "_2"))
    m = m[m["vehicle_id_1"] < m["vehicle_id_2"]]
    hit = (((m["x_1"] - m["x_2"]).abs() < (m["length_1"] + m["length_2"]) / 2) &
           ((m["y_1"] - m["y_2"]).abs() < (m["width_1"] + m["width_2"]) / 2))
    m = m[hit]
    if len(m):
        pairs = m.groupby(["vehicle_id_1", "vehicle_id_2"]).agg(
            r1=("role_1", "first"), r2=("role_2", "first"), steps=("tau", "size")).reset_index()
        for _, p in pairs.iterrows():
            for vid, role in [(p["vehicle_id_1"], p["r1"]), (p["vehicle_id_2"], p["r2"])]:
                flags.append(pd.DataFrame([{"scenario_id": sid, "vehicle_id": vid, "role": role,
                                            "flag": "box overlap (seconds)", "value": p["steps"] / 100}]))
fl = pd.concat(flags, ignore_index=True)
fl.to_csv(PLOT_DIR / "screening_cars.csv", index=False)

# ---------- summaries
print("===== 1. WARNING SIGNS: number of cars (and scenarios), by role =====")
t = fl.groupby(["flag", "role"]).agg(cars=("vehicle_id", "nunique"), scenarios=("scenario_id", "nunique"))
print(t.unstack("role").fillna(0).astype(int).to_string())

sc = fl.groupby("scenario_id").agg(
    n_flags=("flag", "size"), kinds=("flag", lambda f: "; ".join(sorted(set(f)))),
    on_ego_or_hazard=("role", lambda r: bool(r.isin(["ego", "hazard"]).any())),
    worst_accel=("value", lambda v: np.nan)).reset_index()
acc = fl[fl["flag"] == "acceleration > mu*g"].groupby("scenario_id")["value"].max()
ovl = fl[fl["flag"] == "box overlap (seconds)"].groupby("scenario_id")["value"].max()
sc["worst_accel"] = sc["scenario_id"].map(acc)
sc["longest_overlap_s"] = sc["scenario_id"].map(ovl)
sc = sc.merge(lib[["scenario_id", "split", "type", "source"]], on="scenario_id")
sc.to_csv(PLOT_DIR / "screening_scenarios.csv", index=False)

print("\n===== 2. SCENARIOS WITH ANY WARNING, by set and type (of all scenarios) =====")
tot = pd.crosstab(lib["split"], lib["type"])
hit = pd.crosstab(sc["split"], sc["type"]).reindex_like(tot).fillna(0).astype(int)
print((hit.astype(str) + " / " + tot.astype(str)).to_string())
print("scenarios with a warning on the ego or hazard car itself:", int(sc["on_ego_or_hazard"].sum()))

print("\n===== 3. THE 15 MOST SUSPICIOUS SCENARIOS =====")
top = sc.sort_values(["on_ego_or_hazard", "n_flags", "longest_overlap_s", "worst_accel"],
                     ascending=False).head(15)
print(top[["scenario_id", "split", "type", "n_flags", "on_ego_or_hazard", "longest_overlap_s", "worst_accel",
           "kinds"]].to_string(index=False))