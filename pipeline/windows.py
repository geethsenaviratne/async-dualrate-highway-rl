"""Step 1.6: cut fixed 5 s clips (2 s before, 3 s after the onset) around each accepted hazard event."""
import numpy as np
import pandas as pd
from pathlib import Path
from pipeline.smooth import DT

PRE_S, POST_S = 2.0, 3.0    # s     clip around the onset (research plan step 1.6)
RANGE_M = 100.0             # m     proposal 3.1.2: vehicles within a 100 m horizon
LANE_BAND = 1               # lanes keep cars in the ego's lane and the lanes next to it
MAX_OTHERS = 20             # cars  proposal 1.5: background traffic capped at about 20 vehicles
KEEP = ["vehicle_id", "frame", "t", "x", "y", "v_s", "a_s", "lane", "length", "width", "glitch"]
INFO = ["type", "split", "source", "location", "recording_id", "hazard_vehicle", "ego_vehicle",
        "frame_onset", "t_onset"]


def highd_directions(raw_dir="data/raw/highd"):
    """(recording number, track id) -> drivingDirection (1 or 2), from highD's tracksMeta files."""
    out = {}
    for f in Path(raw_dir).rglob("*_tracksMeta.csv"):
        rec = int(f.name.split("_")[0])
        m = pd.read_csv(f, usecols=["id", "drivingDirection"])
        out.update({(rec, int(i)): int(d) for i, d in zip(m["id"], m["drivingDirection"])})
    return out


def direction_map(vehicle_ids, directions):
    """vehicle_id -> driving direction. NGSIM is one-directional (0); unknown highD id = -1."""
    out = {}
    for v in vehicle_ids:
        p = v.split("_")
        out[v] = directions.get((int(p[1]), int(p[2])), -1) if p[0] == "highd" else 0
    return out


def cut_windows(df, events, directions):
    """Clips for all events in one dataset table. Returns (clips, scenarios):
    clips = one row per vehicle per frame inside each accepted scenario's window;
    scenarios = one row per event, accepted or rejected with a reason."""
    dt = DT[df["source"].iloc[0]]
    n_pre, n_post = int(round(PRE_S / dt)), int(round(POST_S / dt))
    n_win = n_pre + n_post + 1
    dmap = direction_map(df["vehicle_id"].unique(), directions)
    clips, scen = [], []
    for rec, d in df.groupby("recording_id", sort=False):
        e = events[events["recording_id"] == rec]
        if e.empty:
            continue
        d = d.sort_values("frame", kind="stable")
        fr = d["frame"].to_numpy()
        for _, r in e.iterrows():
            f0, haz, ego = int(r["frame_onset"]), r["hazard_vehicle"], r["ego_vehicle"]
            sid = f"{'B' if r['type'] == 'hard_braking' else 'C'}_{haz}_{f0}"
            info = {"scenario_id": sid, **{k: r[k] for k in INFO}}
            w = d.iloc[np.searchsorted(fr, f0 - n_pre): np.searchsorted(fr, f0 + n_post, side="right")]

            # 1. the ego and the hazard car must both be visible for the whole 5 s
            if not isinstance(ego, str):
                reason = "no following vehicle (no ego)"
            elif (w["vehicle_id"] == ego).sum() < n_win:
                reason = "ego not visible for the full 5 s"
            elif (w["vehicle_id"] == haz).sum() < n_win:
                reason = "hazard vehicle not visible for the full 5 s"
            else:
                reason = ""
            if reason:
                scen.append({**info, "status": "rejected", "reason": reason})
                continue

            # 2. surrounding cars: same direction, within 100 m, ego lane +- 1, at any moment in the window
            ego_rows = w[w["vehicle_id"] == ego]
            ego_x = ego_rows.set_index("frame")["x"]
            ego_lane = ego_rows.loc[ego_rows["frame"] == f0, "lane"].iloc[0]
            o = w[(w["vehicle_id"] != ego) & (w["vehicle_id"] != haz)]
            o = o[o["vehicle_id"].map(dmap) == dmap[ego]]
            dx = np.abs(o["x"].to_numpy() - ego_x.reindex(o["frame"]).to_numpy())
            near = (dx <= RANGE_M) & (np.abs(o["lane"].to_numpy() - ego_lane) <= LANE_BAND)
            closest = (pd.Series(dx[near], index=o["vehicle_id"].to_numpy()[near])
                       .groupby(level=0).min().sort_values())
            kept = list(closest.index[:MAX_OTHERS])               # the 20 nearest, if more

            # 3. the clip: every row of the kept cars inside the window
            c = w.loc[w["vehicle_id"].isin([ego, haz] + kept), KEEP].copy()
            c["role"] = np.select([c["vehicle_id"] == ego, c["vehicle_id"] == haz], ["ego", "hazard"], "other")
            c["tau"] = np.round((c["frame"] - f0) * dt, 3)         # time from onset, -2.0 ... +3.0 s
            c.insert(0, "scenario_id", sid)
            if c.loc[c["role"] == "ego", "glitch"].any():           # same rule as for cut-ins in step 1.5
                scen.append({**info, "status": "rejected", "reason": "glitch in ego during the clip"})
                continue
            frames_per = c.groupby("vehicle_id").size()
            clips.append(c)
            scen.append({**info, "status": "accepted", "reason": "", "ego_lane": ego_lane,
                         "n_frames": n_win,
                         "n_others_found": len(closest), "n_others_kept": len(kept),
                         "n_others_partial": int((frames_per.reindex(kept) < n_win).sum()),
                         "glitch_in_clip": bool(c["glitch"].any())})
    clips = pd.concat(clips, ignore_index=True) if clips else pd.DataFrame()
    return clips, pd.DataFrame(scen)