import numpy as np
import pandas as pd
from pathlib import Path
from pipeline.smooth import DT

IN = Path("data/processed/stage1_4")
PRE_S, POST_S = 2.0, 3.0
RANGE_M = 100.0                                   # proposal: 100 m observation horizon

ev = pd.read_parquet("data/processed/stage1_5/events.parquet")
acc = ev[ev["status"] == "accepted"].copy()
print("accepted events:\n" + acc.groupby(["type", "split"]).size().to_string())


def lane_groups(lanes):
    """Split lane ids into carriageways: a gap in the numbers = the other driving direction."""
    u = np.sort(pd.unique(lanes.dropna()))
    groups, cur = [], [u[0]]
    for a, b in zip(u[:-1], u[1:]):
        if b - a > 1:
            groups.append(cur)
            cur = []
        cur.append(b)
    groups.append(cur)
    return groups


rows = []
files = [IN / "ngsim_geometry.parquet"] + sorted((IN / "highd").glob("highd_*.parquet"))
for f in files:
    df = pd.read_parquet(f, columns=["source", "recording_id", "vehicle_id", "frame", "t", "x", "lane"])
    dt = DT[df["source"].iloc[0]]
    n_pre, n_post = int(round(PRE_S / dt)), int(round(POST_S / dt))
    span = df.groupby("vehicle_id")["t"].agg(["min", "max"])
    for rec, d in df.groupby("recording_id"):
        e = acc[acc["recording_id"] == rec]
        if e.empty:
            continue
        d = d.sort_values("frame", kind="stable")
        fr = d["frame"].to_numpy()
        groups = lane_groups(d["lane"])
        if f.name == "highd_01.parquet":
            print(f"\nlane groups in {rec}: {groups}")
        for _, r in e.iterrows():
            f0 = int(r["frame_onset"])
            ego = r["ego_vehicle"]
            has_ego = isinstance(ego, str)
            ego_full = has_ego and ego in span.index and \
                (r["t_onset"] - span.at[ego, "min"] >= PRE_S) and (span.at[ego, "max"] - r["t_onset"] >= POST_S)
            ref = ego if ego_full else r["hazard_vehicle"]           # car the 100 m range is measured from
            lo, hi = np.searchsorted(fr, f0 - n_pre), np.searchsorted(fr, f0 + n_post, side="right")
            w = d.iloc[lo:hi]
            refx = w[w["vehicle_id"] == ref].set_index("frame")["x"]
            ref_lane = w.loc[(w["vehicle_id"] == ref) & (w["frame"] == f0), "lane"]
            grp = next((g for g in groups if len(ref_lane) and ref_lane.iloc[0] in g), [])
            w = w[w["lane"].isin(grp)]
            dx = (w["x"].to_numpy() - refx.reindex(w["frame"]).to_numpy())
            near = w.loc[np.abs(dx) <= RANGE_M, "vehicle_id"].unique()
            others = set(near) - {ref, r["hazard_vehicle"], ego}
            rows.append({"type": r["type"], "source": r["source"], "split": r["split"],
                         "has_ego": has_ego, "ego_full_window": ego_full,
                         "frames_ref": len(refx), "frames_expected": n_pre + n_post + 1,
                         "n_others": len(others)})
    print(f"{f.stem} done", end="\r")

s = pd.DataFrame(rows)
print("\n\n===== EGO CHECK (braking events) =====")
b = s[s["type"] == "hard_braking"]
print(pd.crosstab(b["split"], [b["has_ego"], b["ego_full_window"]]).to_string())
print("\n===== FRAMES IN THE 5 s WINDOW (reference car) =====")
print(s.groupby("source")[["frames_ref", "frames_expected"]].agg(["min", "max"]).to_string())
print("\n===== OTHER CARS within 100 m, same carriageway, during the window =====")
print(s.groupby(["source", "type"])["n_others"].describe()[["mean", "50%", "max"]].round(1).to_string())
print("events with more than 20 other cars:", int((s["n_others"] > 20).sum()), "of", len(s))