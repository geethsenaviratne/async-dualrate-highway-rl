import numpy as np
import pandas as pd

pd.set_option("display.width", 180)
scen = pd.read_parquet("data/processed/stage1_6/scenarios.parquet")
scen = scen[scen["status"] == "accepted"]
clips = pd.read_parquet("data/processed/stage1_6/clips.parquet", columns=["scenario_id", "vehicle_id"]).drop_duplicates()

print("===== 1. SCENARIOS PER SPLIT AND LOCATION =====")
print(pd.crosstab([scen["split"], scen["location"]], scen["type"], margins=True).to_string())

tr = scen[scen["split"] == "train highD 1-4"]
print("\n===== 2. TRAINING LOCATIONS: scenarios per recording =====")
rec = pd.crosstab([tr["location"], tr["recording_id"]], tr["type"])
rec["total"] = rec.sum(axis=1)
print(rec.to_string())
print("\nrecordings per training location:", tr.groupby("location")["recording_id"].nunique().to_dict())

print("\n===== 3. CARS SHARED BETWEEN SCENARIOS =====")
v = clips.merge(scen[["scenario_id", "split", "recording_id"]], on="scenario_id")
n_scen = v.groupby("vehicle_id")["scenario_id"].nunique()
print("cars in clips:", len(n_scen), "| cars that appear in 2 or more scenarios:", int((n_scen > 1).sum()))
print("cars that appear in two different splits (must be 0):", int((v.groupby("vehicle_id")["split"].nunique() > 1).sum()))
print("cars that appear in two different recordings (must be 0):",
      int((v.groupby("vehicle_id")["recording_id"].nunique() > 1).sum()))
pairs = v.merge(v, on="vehicle_id")
pairs = pairs[pairs["scenario_id_x"] < pairs["scenario_id_y"]].drop_duplicates(["scenario_id_x", "scenario_id_y"])
linked = set(pairs["scenario_id_x"]) | set(pairs["scenario_id_y"])
print("scenarios that share at least one car with another scenario:", len(linked), "of", len(scen))
print("   of these, in the training split:", int(tr["scenario_id"].isin(linked).sum()), "of", len(tr))