import numpy as np
import pandas as pd

ev = pd.read_parquet("data/processed/stage1_5/events.parquet")
c = ev[(ev["type"] == "cut_in") & (ev["status"] == "accepted")].copy()
c["dv"] = c["v_hazard"] - c["v_ego"]                   # > 0: cutter faster than ego

print("accepted cut-ins per split:", c["split"].value_counts().to_dict())
print("\n===== ego speed at entry [m/s] (count per split) =====")
print(pd.crosstab(pd.cut(c["v_ego"], [0, 5, 10, 15, 20, 25, 30, 50]), c["split"]).to_string())
print("\n===== medians per split =====")
print(c.groupby("split")[["v_ego", "v_hazard", "dv", "gap_entry", "thw_entry"]].median().round(2).to_string())
print("\n===== gap at entry below 1 m / 2 m (count per split) =====")
print(pd.DataFrame({"gap < 1 m": (c["gap_entry"] < 1).groupby(c["split"]).sum(),
                    "gap < 2 m": (c["gap_entry"] < 2).groupby(c["split"]).sum()}).T.to_string())
print("\n===== lane the cutter came from (count per split) =====")
print(pd.crosstab(c["from_lane"], c["split"]).to_string())
print("\n===== cut-ins left with ego speed >= 10 m/s and >= 15 m/s =====")
for vmin in (10, 15):
    print(f"v_ego >= {vmin}:", (c["v_ego"] >= vmin).groupby(c["split"]).sum().to_dict())