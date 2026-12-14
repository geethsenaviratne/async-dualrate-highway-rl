import numpy as np
import pandas as pd

RES = "results/stage1"
ROAD = "data/processed/stage1_8/clips_road.parquet"
OBS = "data/processed/stage1_8/obs_raw.parquet"

miss = pd.read_csv(f"{RES}/slot_match_misses.csv")
ids = miss["scenario_id"].tolist()
road = pd.read_parquet(ROAD, columns=["scenario_id", "vehicle_id", "role", "tau", "x", "y", "length"],
                       filters=[("scenario_id", "in", ids)])
obs = pd.read_parquet(OBS, columns=["scenario_id", "tau", "same_ahead_dx", "same_ahead_dy"],
                      filters=[("scenario_id", "in", ids)])
road["t"] = (road["tau"] * 100).round().astype(int)
obs["t"] = (obs["tau"] * 100).round().astype(int)

rows = []
for p in miss.itertuples():
    t0 = 50 if p.type == "cut_in" else 0                       # same moments as the step 1.8 check
    d = road[(road["scenario_id"] == p.scenario_id) & (road["t"] == t0)].copy()
    e = d[d["role"] == "ego"].iloc[0]
    h = d[d["role"] == "hazard"]
    o = obs[(obs["scenario_id"] == p.scenario_id) & (obs["t"] == t0)].iloc[0]
    d["rdx"] = d["x"] - e["x"]
    d["rdy"] = d["y"] - e["y"]
    d["gap"] = np.sign(d["rdx"]) * (d["rdx"].abs() - (d["length"] + e["length"]) / 2)
    who = d[((d["rdx"] - o["same_ahead_dx"]).abs() < 0.05) | ((d["gap"] - o["same_ahead_dx"]).abs() < 0.05)]
    hz = h.iloc[0] if len(h) else None
    between = 0
    if hz is not None:
        hr = d.loc[d["role"] == "hazard"].iloc[0]
        between = int(((d["role"] == "other") & (d["rdx"] > 0) & (d["rdx"] < hr["rdx"]) &
                       (d["rdy"].abs() < 1.8)).sum())
    rows.append(dict(scenario_id=p.scenario_id, source=p.source, type=p.type,
                     hazard_present=hz is not None,
                     hazard_dx=round(float(d.loc[d["role"] == "hazard", "rdx"].iloc[0]), 2) if hz is not None else np.nan,
                     hazard_dy=round(float(d.loc[d["role"] == "hazard", "rdy"].iloc[0]), 2) if hz is not None else np.nan,
                     slot_dx=round(float(o["same_ahead_dx"]), 2), slot_dy=round(float(o["same_ahead_dy"]), 2),
                     slot_car=who["role"].iloc[0] + " " + who["vehicle_id"].iloc[0] if len(who) else "none (empty)",
                     cars_between=between))
out = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(out.to_string(index=False))
print("\nsummary:")
print(out.groupby(["source", "type"]).agg(n=("scenario_id", "size"),
                                         hazard_missing=("hazard_present", lambda s: (~s).sum()),
                                         far_hazard=("hazard_dx", lambda s: (s > 95).sum()),
                                         car_in_between=("cars_between", lambda s: (s > 0).sum())).to_string())