import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path

ROAD = "data/processed/stage1_8/clips_road.parquet"
OBS = "data/processed/stage1_8/obs_raw.parquet"
LIB = "data/processed/stage1_9/scenario_library.parquet"
RES = Path("results/stage1")
OUT = Path("data/processed/stage1_10")
OUT.mkdir(parents=True, exist_ok=True)

MOTORCYCLE_MAX_LEN = 2.5    # m; the shortest common car (Smart Fortwo) is about 2.7 m
LONG_VEHICLE_MIN_LEN = 8.0  # m; truck/bus flag only, not a reject rule
TOL = 0.05                  # m; matching a car to an observation slot

lib = pd.read_parquet(LIB)
road = pd.read_parquet(ROAD, columns=["scenario_id", "vehicle_id", "role", "tau", "x", "y", "length", "width", "speed"])
for c in ["length", "width", "speed"]:                       # x and y stay full precision (heading needs it)
    road[c] = road[c].astype("float32")
road["t"] = (road["tau"] * 100).round().astype(int)          # integer 0.01 s step, safe for joins
rej = []

# ---------- every overlapping pair in every scenario
pairs = []
for sid, d in road.groupby("scenario_id", sort=False):
    a = d[["vehicle_id", "role", "t", "x", "y", "length", "width"]]
    m = a.merge(a, on="t", suffixes=("_1", "_2"))
    m = m[m["vehicle_id_1"] < m["vehicle_id_2"]]
    hit = m[((m["x_1"] - m["x_2"]).abs() < (m["length_1"] + m["length_2"]) / 2) &
            ((m["y_1"] - m["y_2"]).abs() < (m["width_1"] + m["width_2"]) / 2)]
    if len(hit):
        g = hit.groupby(["vehicle_id_1", "vehicle_id_2", "role_1", "role_2"]).size().rename("steps").reset_index()
        g["scenario_id"] = sid
        pairs.append(g)
pairs = pd.concat(pairs, ignore_index=True)

# ---------- R1: ego or hazard car in an overlap
r1 = pairs[pairs["role_1"].isin(["ego", "hazard"]) | pairs["role_2"].isin(["ego", "hazard"])]
for p in r1.itertuples():
    rej.append((p.scenario_id, "R1 ego/hazard overlap",
                f"{p.role_1} {p.vehicle_id_1} x {p.role_2} {p.vehicle_id_2}: {p.steps / 100:.2f} s"))

# ---------- R2 and R5: size and frozen speed of the ego and hazard car
eh = (road[road["role"].isin(["ego", "hazard"])].groupby(["scenario_id", "role"])
      .agg(length=("length", "first"), v_min=("speed", "min"), v_max=("speed", "max")).reset_index()
      .merge(lib[["scenario_id", "source"]], on="scenario_id"))
eh["v_range"] = eh["v_max"] - eh["v_min"]
ref = eh.loc[eh["source"] == "highd", "v_range"].min()
for p in eh[eh["length"] < MOTORCYCLE_MAX_LEN].itertuples():
    rej.append((p.scenario_id, "R2 motorcycle", f"{p.role} length {p.length:.2f} m"))
for p in eh[(eh["source"] == "ngsim") & (eh["v_range"] < ref)].itertuples():
    rej.append((p.scenario_id, "R5 frozen speed",
                f"{p.role} speed range {p.v_range:.3f} m/s (highD minimum {ref:.3f})"))

# ---------- bad surrounding cars (for R3)
fl = pd.read_csv(RES / "screening_cars.csv")
kcol = next((c for c in ["kind", "kinds", "flag", "flags", "warning"] if c in fl.columns), None)
if kcol is None:
    raise SystemExit(f"screening_cars.csv columns are {list(fl.columns)}: tell me which one holds the warning type")
bad = pd.concat([
    fl.loc[fl[kcol].astype(str).str.contains("accel"), ["scenario_id", "vehicle_id"]].assign(kind="accel > mu*g"),
    pairs.loc[pairs["role_1"] == "other", ["scenario_id", "vehicle_id_1"]]
         .rename(columns={"vehicle_id_1": "vehicle_id"}).assign(kind="overlap"),
    pairs.loc[pairs["role_2"] == "other", ["scenario_id", "vehicle_id_2"]]
         .rename(columns={"vehicle_id_2": "vehicle_id"}).assign(kind="overlap"),
]).astype({"vehicle_id": str}).drop_duplicates(["scenario_id", "vehicle_id"])

# ---------- matching cars to the 6 observation slots (obs_raw is in the ego's own frame)
ego = road[road["role"] == "ego"][["scenario_id", "t", "x", "y", "length"]].sort_values(["scenario_id", "t"])
psi = []
for sid, g in ego.groupby("scenario_id", sort=False):                # ego heading from its own path
    psi.append(pd.Series(np.arctan2(np.gradient(g["y"].to_numpy()), np.gradient(g["x"].to_numpy())), index=g.index))
ego = ego.assign(psi=pd.concat(psi)).rename(columns={"x": "xe", "y": "ye", "length": "le"})

def relative(cars):
    r = road.merge(cars, on=["scenario_id", "vehicle_id"]).merge(ego, on=["scenario_id", "t"])
    rx, ry = r["x"] - r["xe"], r["y"] - r["ye"]
    c, s = np.cos(r["psi"]), np.sin(r["psi"])
    half = (r["length"] + r["le"]) / 2
    r["rdx"], r["rdy"] = rx, ry                                      # road frame
    r["bdx"], r["bdy"] = c * rx + s * ry, -s * rx + c * ry           # ego's own frame, as in obs_raw
    r["gdx"] = np.sign(r["rdx"]) * (r["rdx"].abs() - half)
    r["bgdx"] = np.sign(r["bdx"]) * (r["bdx"].abs() - half)
    return r

names = pq.read_schema(OBS).names
slots = [c[:-3] for c in names if c.endswith("_dx") and f"{c[:-3]}_dy" in names]
obs = pd.read_parquet(OBS, columns=["scenario_id", "tau"] + [f"{s}_{k}" for s in slots for k in ("dx", "dy")])
obs["t"] = (obs["tau"] * 100).round().astype(int)

def close(a, b):
    return ((a - b).abs() < TOL) | ((a + b).abs() < TOL)

def in_slots(rel):
    found = []
    for s in slots:
        m = rel.merge(obs[["scenario_id", "t", f"{s}_dx", f"{s}_dy"]], on=["scenario_id", "t"])
        sdx, sdy = m[f"{s}_dx"], m[f"{s}_dy"]
        road_ok = (close(sdx, m["rdx"]) | close(sdx, m["gdx"])) & close(sdy, m["rdy"])
        ego_ok = (close(sdx, m["bdx"]) | close(sdx, m["bgdx"])) & close(sdy, m["bdy"])
        hit = m[road_ok | ego_ok]
        if len(hit):
            found.append(hit.groupby(["scenario_id", "vehicle_id"]).size().rename("steps").reset_index().assign(slot=s))
    return pd.concat(found, ignore_index=True) if found else pd.DataFrame(columns=["scenario_id", "vehicle_id", "steps", "slot"])

# ---------- sanity check + R6: the hazard car must appear in an observation slot at least once
hz = road[road["role"] == "hazard"][["scenario_id", "vehicle_id"]].drop_duplicates()
found = in_slots(relative(hz))["scenario_id"].unique()
share = len(found) / len(hz)
print(f"slot matching check: hazard car found in a slot in {share:.1%} of scenarios (slots: {slots})")
if share < 0.9:
    raise SystemExit("slot matching does not work: paste me this output")
never = lib[~lib["scenario_id"].isin(found)][["scenario_id", "source", "type", "split"]]
never.to_csv(RES / "slot_match_misses.csv", index=False)
print("hazard car never inside the agent's observation:")
print(never.to_string(index=False))
for sid in never["scenario_id"]:
    rej.append((sid, "R6 hazard never observed", "hazard car never in any of the 6 observation slots during the clip"))

# ---------- R3: a bad surrounding car sitting in one of the 6 observation slots
seen = in_slots(relative(bad)).merge(bad, on=["scenario_id", "vehicle_id"])
for p in seen.itertuples():
    rej.append((p.scenario_id, "R3 bad car in observation",
                f"{p.kind} car {p.vehicle_id} in {p.slot} slot for {p.steps / 100:.2f} s"))

# ---------- rejection log and final library
rej = pd.DataFrame(rej, columns=["scenario_id", "rule", "detail"]).drop_duplicates()
rej = rej.merge(lib[["scenario_id", "split", "type", "source"]], on="scenario_id")
rej.sort_values(["scenario_id", "rule"]).to_csv(RES / "rejection_log.csv", index=False)

out = lib[~lib["scenario_id"].isin(rej["scenario_id"])].copy()
lens = eh.pivot(index="scenario_id", columns="role", values="length").add_suffix("_length")
out = out.merge(lens, left_on="scenario_id", right_index=True)
out["ego_long_vehicle"] = out["ego_length"] > LONG_VEHICLE_MIN_LEN
out.to_parquet(OUT / "scenario_library_final.parquet", index=False)

# ---------- report
print("\nscenarios rejected per rule (one scenario can break several rules):")
print(rej.groupby(["rule", "source"])["scenario_id"].nunique().to_string())
print(f"\nrejected scenarios in total: {rej['scenario_id'].nunique()} of {len(lib)}")
before = lib.groupby(["split", "type"]).size().rename("before")
after = out.groupby(["split", "type"]).size().rename("after")
print("\n", pd.concat([before, after], axis=1).fillna(0).astype(int).to_string())
print("\nlong-vehicle (truck/bus) egos kept, per split and type:")
print(out.groupby(["split", "type"])["ego_long_vehicle"].agg(["sum", "size"]).to_string())

log = pd.read_csv(RES / "visual_inspection_log.csv")
log["rule_verdict"] = np.where(log["scenario_id"].isin(rej["scenario_id"]), "REJECT", "OK")
print("\nmy eye vs the rules (20 inspected scenarios):")
print(pd.crosstab(log["verdict"], log["rule_verdict"]).to_string())
dis = log[log["verdict"] != log["rule_verdict"]]
if len(dis):
    print("\ndisagreements:")
    print(dis[["scenario_id", "verdict", "rule_verdict", "notes"]].to_string(index=False))
    print(rej[rej["scenario_id"].isin(dis["scenario_id"])].to_string(index=False))
print(f"\nsaved {OUT / 'scenario_library_final.parquet'} ({len(out)} scenarios) and {RES / 'rejection_log.csv'}")