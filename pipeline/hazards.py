import numpy as np
import pandas as pd
from pipeline.smooth import near_flag, _vehicle_blocks, DT

A_BRAKE = -3.5          # m/s2  hard-braking threshold (proposal)
PERSIST_S = 0.3         # s     a_s must stay below A_BRAKE this long (step 1.3)
MERGE_S = 5.0           # s     braking runs of one vehicle closer than this = one event
TTC_CUTIN = 1.5         # s     cut-in threshold on TTC at lane entry (proposal)
THW_CUTIN = 0.5         # s     cut-in threshold on time headway at lane entry 
CUTIN_RULE = "thw"      # "ttc" = proposal (TTC at entry), "thw" = revised 
V_MIN_CUTIN = 10.0      # m/s   THW rule only: below this, THW no longer measures danger
LANE_LOOKBACK_S = 1.0   # s     new leader must have been in another lane this long ago
PRE_S, POST_S = 2.0, 3.0    # s  clip needed around onset (step 1.6)
MARGIN_S = 3.0          # s     reject if a glitch or overlap is this close
A_PHYS = -10.0          # m/s2  beyond tyre grip

COLS = ["type", "status", "reason", "source", "location", "recording_id",
        "hazard_vehicle", "ego_vehicle", "frame_onset", "t_onset",
        "v_hazard", "v_ego", "a_min", "ttc_entry", "thw_entry", "gap_entry", "from_lane", "to_lane"]


def _prepare(df):
    """Time step, 'bad within 3 s' zone (glitch, leader glitch, overlap) and each vehicle's time span."""
    dt = DT[df["source"].iloc[0]]
    overlap = (df["v_lead"].notna() & (df["gap"] <= 0)).to_numpy()
    bad = (df["glitch"].to_numpy(dtype=bool)
           | df["glitch_lead"].fillna(False).to_numpy(dtype=bool)
           | overlap)
    zone = near_flag(bad, df, MARGIN_S)
    span = df.groupby("vehicle_id")["t"].agg(["min", "max"])
    return dt, zone, span


def _window_ok(vehicle_ids, t0, span):
    """True where the vehicle's trajectory covers PRE_S before and POST_S after t0."""
    lo = span["min"].reindex(vehicle_ids).to_numpy()
    hi = span["max"].reindex(vehicle_ids).to_numpy()
    return (t0 - lo >= PRE_S) & (hi - t0 >= POST_S)


def detect_braking(df, dt, zone, span):
    """Hard-braking events: a_s <= A_BRAKE for at least PERSIST_S. One row per event."""
    a = df["a_s"].to_numpy(dtype=float)
    t = df["t"].to_numpy()
    k = int(round(PERSIST_S / dt)) + 1                 # frames spanning PERSIST_S
    onset, peak, dirty = [], [], []
    for s, e in _vehicle_blocks(df):
        hard = np.nan_to_num(a[s:e], nan=0.0) <= A_BRAKE
        if not hard.any():
            continue
        d = np.diff(np.concatenate([[0], hard.astype(np.int8), [0]]))
        starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)   # runs [start, end)
        last = -np.inf
        for r0, r1 in zip(starts, ends):
            if r1 - r0 < k or t[s + r0] - last < MERGE_S:
                continue                                # too short, or part of the previous event
            last = t[s + r0]
            i0, i1 = s + r0, s + r1
            onset.append(i0)
            peak.append(i0 + int(np.argmin(a[i0:i1])))
            dirty.append(bool(zone[i0:i1].any()))
    if not onset:
        return pd.DataFrame(columns=COLS)

    o = df.iloc[onset]
    ev = pd.DataFrame({
        "type": "hard_braking",
        "source": o["source"].to_numpy(), "location": o["location"].to_numpy(),
        "recording_id": o["recording_id"].to_numpy(),
        "hazard_vehicle": o["vehicle_id"].to_numpy(),
        "ego_vehicle": o["following_id"].to_numpy(),          # car behind at onset
        "frame_onset": o["frame"].to_numpy(), "t_onset": o["t"].to_numpy(),
        "v_hazard": o["v_s"].to_numpy(), "v_ego": np.nan,
        "a_min": a[peak],
        "ttc_entry": np.nan, "thw_entry": np.nan, "gap_entry": np.nan, "from_lane": np.nan,
        "to_lane": o["lane"].to_numpy(),
    })
    win = _window_ok(ev["hazard_vehicle"], ev["t_onset"].to_numpy(), span)
    ev["reason"] = np.select(
        [ev["a_min"].to_numpy() < A_PHYS, np.array(dirty), ~win],
        ["beyond tyre limit", "glitch or overlap within 3 s", "incomplete window"], default="")
    ev["status"] = np.where(ev["reason"] == "", "accepted", "rejected")
    return ev[COLS]


def detect_cutins(df, dt, zone, span):
    """Cut-in events: another vehicle enters the ego's lane ahead. One row per event.
    Also returns lane-entry statistics and the table of all real lane entries."""
    g = df.groupby("vehicle_id", sort=False)
    n1 = int(round(LANE_LOOKBACK_S / dt))
    pre = df["preceding_id"]
    switch = (pre.notna() & (g.cumcount() > 0) & (pre != g["preceding_id"].shift(1))).to_numpy()
    steady = ((df["lane"] == g["lane"].shift(1)) & (df["lane"] == g["lane"].shift(n1))).to_numpy()
    idx = np.flatnonzero(switch & steady)              # ego got a new leader without changing lane
    e = df.iloc[idx][["source", "location", "recording_id", "vehicle_id", "preceding_id",
                      "frame", "t", "lane", "v_s", "v_lead", "gap", "ttc", "thw"]].copy()
    e["row"] = idx

    def lane_at(tab, lag_s, name):
        """The new leader's lane lag_s seconds later (negative lag = earlier)."""
        h = df[["vehicle_id", "frame", "lane"]].rename(
            columns={"vehicle_id": "preceding_id", "lane": name})
        h["frame"] = h["frame"] - int(round(lag_s / dt))
        return tab.merge(h, on=["preceding_id", "frame"], how="left")

    # 1. the new leader came from another lane (1 s earlier)
    e = lane_at(e, -LANE_LOOKBACK_S, "lead_lane_before")
    e = e[e["lead_lane_before"].notna() & (e["lead_lane_before"] != e["lane"])]
    # 2. it stays (0.5 s, 1 s) and does not go back within 3 s
    LAGS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    for lag in LAGS:
        e = lane_at(e, lag, f"lane_after_{lag}")
    stays = ((e["lane_after_0.5"] == e["lane"]) & (e["lane_after_1.0"] == e["lane"])).to_numpy()
    back = np.zeros(len(e), dtype=bool)
    for lag in LAGS:
        back |= (e[f"lane_after_{lag}"] == e["lead_lane_before"]).to_numpy()
    real = stays & ~back
    n_flicker = int((~real).sum())
    e = e[real].copy()

    # 3. lowest TTC to this same cutter during the POST_S seconds after entry
    n3 = int(round(POST_S / dt))
    ttc_all, vid_all, pre_all = df["ttc"].to_numpy(), df["vehicle_id"].to_numpy(), df["preceding_id"].to_numpy()
    min_ttc = np.full(len(e), np.inf)
    for k, (r, cutter) in enumerate(zip(e["row"].to_numpy(), e["preceding_id"].to_numpy())):
        sl = slice(r, min(r + n3 + 1, len(df)))
        same = (vid_all[sl] == vid_all[r]) & (pre_all[sl] == cutter)
        vals = ttc_all[sl][same]
        vals = vals[~np.isnan(vals)]
        if len(vals):
            min_ttc[k] = vals.min()
    e["min_ttc_3s"] = min_ttc

    # 4. rejection checks for EVERY real entry
    lz = pd.DataFrame({"preceding_id": df["vehicle_id"].to_numpy(),
                       "frame": df["frame"].to_numpy(), "lead_zone": zone})
    e = e.merge(lz, on=["preceding_id", "frame"], how="left")
    t0 = e["t"].to_numpy()
    win = _window_ok(e["vehicle_id"], t0, span) & _window_ok(e["preceding_id"], t0, span)
    dirty = zone[e["row"].to_numpy()] | e["lead_zone"].fillna(True).to_numpy(dtype=bool)
    not_ahead = e["ttc"].isna().to_numpy()             # gap <= 0: side by side or mislabelled leader
    slow = (e["v_s"] < V_MIN_CUTIN).to_numpy() if CUTIN_RULE == "thw" else np.zeros(len(e), dtype=bool)
    e["reason"] = np.select([not_ahead, dirty, ~win, slow],
                            ["not ahead at entry (side by side)",
                             "glitch or overlap within 3 s", "incomplete window",
                             f"ego below {V_MIN_CUTIN:.0f} m/s (THW not meaningful)"], default="")

    # 5. select cut-in events with the chosen rule; side-by-side cases kept as rejected
    if CUTIN_RULE == "thw":
        is_cutin = (e["thw"] < THW_CUTIN).to_numpy()      # revised: close at entry
    else:
        is_cutin = (e["ttc"] < TTC_CUTIN).to_numpy()      # proposal: closing fast at entry
    cut = e[is_cutin | not_ahead]
    ev = pd.DataFrame({
        "type": "cut_in",
        "source": cut["source"].to_numpy(), "location": cut["location"].to_numpy(),
        "recording_id": cut["recording_id"].to_numpy(),
        "hazard_vehicle": cut["preceding_id"].to_numpy(),      # the car that cut in
        "ego_vehicle": cut["vehicle_id"].to_numpy(),           # the car cut in front of
        "frame_onset": cut["frame"].to_numpy(), "t_onset": cut["t"].to_numpy(),
        "v_hazard": cut["v_lead"].to_numpy(), "v_ego": cut["v_s"].to_numpy(), "a_min": np.nan,
        "ttc_entry": cut["ttc"].to_numpy(), "thw_entry": cut["thw"].to_numpy(),
        "gap_entry": cut["gap"].to_numpy(),
        "from_lane": cut["lead_lane_before"].to_numpy(), "to_lane": cut["lane"].to_numpy(),
        "reason": cut["reason"].to_numpy(),
    })
    ev["status"] = np.where(ev["reason"] == "", "accepted", "rejected")
    entries = e[["source", "location", "recording_id", "vehicle_id", "preceding_id", "t", "lane",
                 "lead_lane_before", "v_s", "v_lead", "gap", "ttc", "thw", "min_ttc_3s", "reason"]]
    stats = {"lane_entries": len(e), "entries_flicker_or_aborted": n_flicker}
    return ev.reindex(columns=COLS), stats, entries


def detect_hazards(df):
    """All hazard events in one dataset table (step 1.4 output). One row per event.
    Also returns lane-entry statistics and the table of all real lane entries."""
    dt, zone, span = _prepare(df)
    braking = detect_braking(df, dt, zone, span)
    cutins, stats, entries = detect_cutins(df, dt, zone, span)
    events = pd.concat([braking, cutins], ignore_index=True)
    return events, stats, entries