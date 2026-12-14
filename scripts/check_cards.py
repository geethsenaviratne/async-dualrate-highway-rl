import sys
import pandas as pd
import pyarrow.parquet as pq

ROAD = "data/processed/stage1_8/clips_road.parquet"
LIB = "data/processed/stage1_9/scenario_library.parquet"

# ---------- 1. every overlapping pair in the given scenarios
ids = sys.argv[1:]
road = pd.read_parquet(ROAD, filters=[("scenario_id", "in", ids)])
for sid in ids:
    d = road[road["scenario_id"] == sid]
    a = d[["vehicle_id", "role", "tau", "x", "y", "length", "width", "speed"]]
    m = a.merge(a, on="tau", suffixes=("_1", "_2"))
    m = m[m["vehicle_id_1"] < m["vehicle_id_2"]].copy()
    m["over_x"] = (m["length_1"] + m["length_2"]) / 2 - (m["x_1"] - m["x_2"]).abs()
    m["over_y"] = (m["width_1"] + m["width_2"]) / 2 - (m["y_1"] - m["y_2"]).abs()
    hit = m[(m["over_x"] > 0) & (m["over_y"] > 0)]
    print(f"\n=== {sid}")
    if hit.empty:
        print("  no overlapping pairs")
        continue
    pairs = hit.groupby(["vehicle_id_1", "vehicle_id_2", "role_1", "role_2"]).agg(
        seconds=("tau", lambda t: len(t) * 0.01), first_tau=("tau", "min"),
        max_over_x_m=("over_x", "max"), max_over_y_m=("over_y", "max"),
        speed_1=("speed_1", "mean"), speed_2=("speed_2", "mean"),
        x_1=("x_1", "mean")).round(2).reset_index()
    print(pairs.to_string(index=False))

# ---------- 2. ego and hazard car in all 916 scenarios: vehicle type, size, frozen speed
lib = pd.read_parquet(LIB, columns=["scenario_id", "source", "type", "split"])
names = pq.read_schema(ROAD).names
cols = ["scenario_id", "role", "speed", "length", "width"] + (["vclass"] if "vclass" in names else [])
eh = pd.read_parquet(ROAD, columns=cols, filters=[("role", "in", ["ego", "hazard"])])
agg = dict(length=("length", "first"), width=("width", "first"), v_max=("speed", "max"), v_min=("speed", "min"))
if "vclass" in cols:
    agg["vclass"] = ("vclass", "first")
per = eh.groupby(["scenario_id", "role"]).agg(**agg).reset_index().merge(lib, on="scenario_id")
per["v_range"] = per["v_max"] - per["v_min"]

if "vclass" in cols:
    print("\nvehicle class of ego / hazard car:")
    print(pd.crosstab([per["source"], per["role"]], per["vclass"].astype(str)).to_string())
else:
    print("\n(no vclass column in clips_road)")
print("\nshort vehicles (length < 2.5 m, motorcycle size):")
print(per[per["length"] < 2.5].groupby(["source", "role", "type"]).size().to_string())
print("\nlong vehicles (length > 8 m, truck/bus size):")
print(per[per["length"] > 8].groupby(["source", "role", "type"]).size().to_string())
print(per.groupby(["source", "role", "type"]).size().rename("all").to_string())

print("\nspeed range (max - min) over the 5 s clip [m/s]:")
print(per.groupby(["source", "role"])["v_range"].describe(percentiles=[.01, .05, .5]).round(3).to_string())
ref = per.loc[per["source"] == "highd", "v_range"].min()
low = per[(per["source"] == "ngsim") & (per["v_range"] < ref)]
print(f"\nsmallest speed range of any highD ego/hazard car: {ref:.3f} m/s")
print(f"NGSIM ego/hazard cars below that: {len(low)} (in {low['scenario_id'].nunique()} scenarios)")
print(low.sort_values("v_range")[["scenario_id", "role", "type", "v_range", "v_min", "v_max", "length"]]
      .head(25).round(3).to_string(index=False))