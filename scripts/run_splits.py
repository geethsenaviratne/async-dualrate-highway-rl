import numpy as np
import pandas as pd
from pathlib import Path
import pipeline.splits as sp

OUT = Path("data/processed/stage1_9")
OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 180)

scen = pd.read_parquet("data/processed/stage1_6/scenarios.parquet")
scen = scen[scen["status"] == "accepted"].copy()
clips = pd.read_parquet("data/processed/stage1_6/clips.parquet", columns=["scenario_id", "vehicle_id"]).drop_duplicates()
events = pd.read_parquet("data/processed/stage1_5/events.parquet")

# ---------- 1. choose the validation recordings and assign the final splits
val_recs, seed = sp.pick_validation(scen[scen["split"] == "train highD 1-4"])
lib = sp.assign_splits(scen, val_recs)
print("===== 1. VALIDATION RECORDINGS =====")
print("seed used:", seed, "| validation recordings:", val_recs)
rec = sp.recording_table(lib[lib["split_final"].isin(["train", "val"])])
rec["split"] = np.where(rec["recording_id"].isin(val_recs), "val", "train")
print(rec.groupby(["location", "split"]).agg(recordings=("recording_id", "size"), scenarios=("n", "sum"),
                                             braking=("n_brake", "sum")).to_string())

# ---------- 2. the final split table
print("\n===== 2. FINAL SPLITS =====")
order = ["train", "val", "test_highd", "test_ngsim"]
t = pd.crosstab(lib["split_final"], lib["type"], margins=True).reindex(order + ["All"])
t["share of train+val %"] = (100 * t["All"] / t.loc[["train", "val"], "All"].sum()).round(1)
t.loc[["test_highd", "test_ngsim", "All"], "share of train+val %"] = np.nan
print(t.to_string())

# ---------- 3. leakage checks: nothing may be shared between splits
print("\n===== 3. LEAKAGE CHECKS (all must be 0) =====")
v = clips.merge(lib[["scenario_id", "split_final", "recording_id", "location"]], on="scenario_id")
print("recordings in more than one split:", int((lib.groupby("recording_id")["split_final"].nunique() > 1).sum()))
print("cars in more than one split:", int((v.groupby("vehicle_id")["split_final"].nunique() > 1).sum()))
print("test locations (highD 5-6) in train or val:",
      int(lib[lib["split_final"].isin(["train", "val"])]["location"].isin(["highd_loc5", "highd_loc6"]).sum()))
print("NGSIM scenarios in train or val:", int(((lib["source"] == "ngsim") & lib["split_final"].isin(["train", "val"])).sum()))

# ---------- 4. is validation similar to training? (median per split)
print("\n===== 4. TRAIN vs VALIDATION: medians =====")
e = events[events["status"] == "accepted"][["hazard_vehicle", "frame_onset", "v_ego", "v_hazard", "a_min",
                                             "thw_entry", "gap_entry"]]
m = lib.merge(e, on=["hazard_vehicle", "frame_onset"], how="left")
for typ, cols in [("cut_in", ["v_ego", "v_hazard", "gap_entry", "thw_entry"]), ("hard_braking", ["v_hazard", "a_min"])]:
    print(f"{typ}:")
    print(m[m["type"] == typ].groupby("split_final")[cols].median().reindex(order).round(2).to_string())

# ---------- 5. save the scenario library (the Stage 1 output)
keep = ["scenario_id", "split_final", "type", "source", "location", "recording_id", "hazard_vehicle", "ego_vehicle",
        "frame_onset", "t_onset", "ego_lane", "n_frames", "n_others_found", "n_others_kept", "glitch_in_clip"]
lib = lib[keep].rename(columns={"split_final": "split"})
lib["val_seed"] = seed
lib.to_parquet(OUT / "scenario_library.parquet", index=False)
print(f"\nsaved: {OUT / 'scenario_library.parquet'} ({len(lib)} scenarios)")