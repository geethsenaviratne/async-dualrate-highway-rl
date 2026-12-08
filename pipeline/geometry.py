import numpy as np
import pandas as pd


def add_leader_geometry(df):
    """Add gap, closing speed, TTC and time headway to the vehicle ahead in the same lane.

    df: one dataset's table from step 1.3 (needs x, length, v_s, a_s, glitch, preceding_id, frame).

    gap      bumper-to-bumper distance [m] = x_lead - x - (len_lead + length) / 2
    closing  v_s - v_lead [m/s]; positive means the gap is shrinking
    ttc      gap / closing if closing > 0 and gap > 0; inf if not closing or no leader;
             NaN if gap <= 0 (boxes overlap = data error)
    thw      gap / v_s if v_s > 0.1 m/s and gap > 0; otherwise inf (NaN if overlap)
    """
    lead = df[["vehicle_id", "frame", "x", "v_s", "a_s", "length", "glitch"]].rename(columns={
        "vehicle_id": "preceding_id", "x": "x_lead", "v_s": "v_lead",
        "a_s": "a_lead", "length": "len_lead", "glitch": "glitch_lead"})
    out = df.merge(lead, on=["preceding_id", "frame"], how="left")   # leader at the SAME frame

    has_lead = out["x_lead"].notna()
    gap = out["x_lead"] - out["x"] - (out["len_lead"] + out["length"]) / 2
    closing = out["v_s"] - out["v_lead"]
    overlap = has_lead & (gap <= 0)

    with np.errstate(divide="ignore", invalid="ignore"):
        ttc = np.where(has_lead & (gap > 0) & (closing > 0), gap / closing, np.inf)
        thw = np.where(has_lead & (gap > 0) & (out["v_s"] > 0.1), gap / out["v_s"], np.inf)
    ttc[overlap.to_numpy()] = np.nan
    thw[overlap.to_numpy()] = np.nan

    out["gap"] = gap
    out["closing"] = closing
    out["ttc"] = ttc
    out["thw"] = thw
    return out.drop(columns=["x_lead"])