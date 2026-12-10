import pandas as pd
from pathlib import Path
import pipeline.windows as wn

IN = Path("data/processed/stage1_4")
OUT = Path("data/processed/stage1_6")
PLOT_DIR = Path("results/stage1")
OUT.mkdir(parents=True, exist_ok=True)

ev = pd.read_parquet("data/processed/stage1_5/events.parquet")
acc = ev[ev["status"] == "accepted"]
directions = wn.highd_directions()
print("highD vehicles with a known driving direction:", len(directions))

files = [IN / "ngsim_geometry.parquet"] + sorted((IN / "highd").glob("highd_*.parquet"))
clips, scen = [], []
for f in files:
    df = pd.read_parquet(f, columns=wn.KEEP + ["source", "recording_id"])
    e = acc[acc["recording_id"].isin(df["recording_id"].unique())]
    if e.empty:
        continue
    if df["source"].iloc[0] == "highd":
        unknown = sum(wn.direction_map(df["vehicle_id"].unique(), directions)[v] == -1
                      for v in df["vehicle_id"].unique())
        assert unknown == 0, f"{f.stem}: {unknown} vehicles without a driving direction"
    c, s = wn.cut_windows(df, e, directions)
    clips.append(c); scen.append(s)
    print(f"{f.stem} done", end="\r")

clips = pd.concat(clips, ignore_index=True)
scen = pd.concat(scen, ignore_index=True)
clips.to_parquet(OUT / "clips.parquet", index=False)
scen.to_parquet(OUT / "scenarios.parquet", index=False)
scen[scen["status"] == "rejected"].to_csv(PLOT_DIR / "scenario_rejections.csv", index=False)

ok = scen[scen["status"] == "accepted"]
print("\n\n===== SCENARIOS =====")
print(pd.crosstab([scen["type"], scen["status"]], scen["split"], margins=True).to_string())
print("\n===== REJECTION REASONS =====")
print(scen[scen["status"] == "rejected"].groupby(["type", "reason"]).size().to_string())

print("\n===== FIXED LENGTH CHECK (ego and hazard car must have every frame) =====")
main = clips[clips["role"].isin(["ego", "hazard"])]
n = main.groupby(["scenario_id", "role"]).size().reset_index(name="frames")
n = n.merge(ok[["scenario_id", "source", "n_frames"]], on="scenario_id")
print(n.groupby("source")["frames"].agg(["min", "max"]).to_string())
print("all complete:", bool((n["frames"] == n["n_frames"]).all()),
      "| tau range:", clips["tau"].min(), "to", clips["tau"].max())

print("\n===== SURROUNDING CARS per scenario (same direction, 100 m, ego lane +- 1) =====")
print(ok.groupby("source")[["n_others_found", "n_others_kept", "n_others_partial"]]
      .describe().loc[:, (slice(None), ["mean", "50%", "max"])].round(1).to_string())
print("scenarios where the 20-car cap was used:", int((ok["n_others_found"] > wn.MAX_OTHERS).sum()), "of", len(ok))
print("scenarios with a tracking glitch somewhere in the clip:", int(ok["glitch_in_clip"].sum()))
print(f"\nclips: {len(clips):,} rows, {clips['scenario_id'].nunique()} scenarios -> {OUT / 'clips.parquet'}")