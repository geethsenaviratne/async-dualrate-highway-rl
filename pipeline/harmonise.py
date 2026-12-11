"""Step 1.8: harmonisation — one road frame for both datasets, the proposal's ego-centric observation s_t,
and fixed normalisation bounds (the same for NGSIM and highD). observe() and normalise() are reused online in Stage 2-3."""
import numpy as np
import pandas as pd

HORIZON_M = 100.0       # m   proposal 3.1.2: vehicles within a 100 m horizon
TTC_MAX = 10.0          # s   proposal 3.1.2: TTC capped at 10 s
LANE_W = 3.7            # m   nominal lane width, only for empty slots (measured 3.6-3.8 m)
H = 0.01                # s   100 Hz
SLOTS = ["same_ahead", "same_behind", "left_ahead", "left_behind", "right_ahead", "right_behind"]
REL = ["dx", "dy", "dvx", "dvy", "ttc"]
FEATURES = ["vx", "vy", "r", "ax"] + [f"{s}_{f}" for s in SLOTS for f in REL]     # 4 + 6 x 5 = 34
BOUNDS = {                               # FIXED physical bounds, identical for both datasets
    "vx": (0.0, 50.0), "vy": (-5.0, 5.0), "r": (-1.0, 1.0), "ax": (-8.0, 3.0),
    "dx": (-HORIZON_M, HORIZON_M), "dy": (-10.0, 10.0), "dvx": (-20.0, 20.0), "dvy": (-5.0, 5.0),
    "ttc": (0.0, TTC_MAX)}


def bounds_of(feature):
    return BOUNDS[feature.split("_")[-1]]          # "same_ahead_dvx" -> "dvx"


def road_frame(hz):
    """Shift every scenario so the ego starts at (0, 0) at tau = -2 s. The axes already agree in both
    datasets (x = driving direction, y = towards higher lane numbers; checked in inspect_frames)."""
    start = hz[(hz["role"] == "ego") & np.isclose(hz["tau"], -2.0)].set_index("scenario_id")[["x", "y"]]
    o = start.reindex(hz["scenario_id"]).to_numpy()
    hz = hz.copy()
    hz["x"], hz["y"] = hz["x"].to_numpy() - o[:, 0], hz["y"].to_numpy() - o[:, 1]
    return hz, start.rename(columns={"x": "x0", "y": "y0"})


def observe(hz):
    """The proposal's state s_t for the ego at every 100 Hz step: ego part (body frame) + 6 slots
    (nearest car ahead / behind in the ego's lane, the left lane and the right lane, within 100 m).
    Returns one row per (scenario_id, tau) with the 34 FEATURES and the vehicle id in each slot."""
    ego = hz[hz["role"] == "ego"].sort_values(["scenario_id", "tau"]).reset_index(drop=True)
    c, s = np.cos(ego["heading"].to_numpy()), np.sin(ego["heading"].to_numpy())
    r = ego.groupby("scenario_id")["heading"].transform(lambda h: np.gradient(np.unwrap(h.to_numpy()), H))
    obs = pd.DataFrame({"scenario_id": ego["scenario_id"], "tau": ego["tau"],
                        "vx": c * ego["vx"] + s * ego["vy"], "vy": -s * ego["vx"] + c * ego["vy"],
                        "r": r.to_numpy(), "ax": c * ego["ax"] + s * ego["ay"]})

    # other cars relative to the ego, rotated into the ego's heading frame (proposal: R(psi)^T)
    e = ego[["scenario_id", "tau", "x", "y", "vx", "vy", "heading", "lane", "length", "width"]]
    e = e.rename(columns={k: k + "_e" for k in ["x", "y", "vx", "vy", "heading", "lane", "length", "width"]})
    o = hz[hz["role"] != "ego"].merge(e, on=["scenario_id", "tau"])
    c, s = np.cos(o["heading_e"]), np.sin(o["heading_e"])
    px, py = o["x"] - o["x_e"], o["y"] - o["y_e"]
    qx, qy = o["vx"] - o["vx_e"], o["vy"] - o["vy_e"]
    o["dx"], o["dy"] = c * px + s * py, -s * px + c * py
    o["dvx"], o["dvy"] = c * qx + s * qy, -s * qx + c * qy
    o["side"] = o["lane"] - o["lane_e"]                   # -1 left (median side), 0 same lane, +1 right
    o = o[o["side"].isin([-1, 0, 1]) & (o["dx"].abs() <= HORIZON_M)].copy()

    # TTC: closing (gap shrinking) AND overlapping sideways (on a collision course); otherwise TTC_MAX
    gap = o["dx"].abs() - (o["length"] + o["length_e"]) / 2
    closing = o["dx"] * o["dvx"] < 0
    overlap = o["dy"].abs() < (o["width"] + o["width_e"]) / 2
    ttc = np.where(overlap & (gap <= 0), 0.0,
                   np.where(overlap & closing, gap / o["dvx"].abs().clip(lower=1e-6), TTC_MAX))
    o["ttc"] = np.clip(ttc, 0.0, TTC_MAX)

    # the nearest car in each slot
    o["slot"] = o["side"].map({-1: "left", 0: "same", 1: "right"}) + np.where(o["dx"] > 0, "_ahead", "_behind")
    o["adx"] = o["dx"].abs()
    o = o.sort_values(["scenario_id", "tau", "slot", "adx"]).drop_duplicates(["scenario_id", "tau", "slot"])
    wide = o.set_index(["scenario_id", "tau", "slot"])[REL + ["vehicle_id"]].unstack("slot")
    wide.columns = [f"{slot}_{f}" if f != "vehicle_id" else f"{slot}_id" for f, slot in wide.columns]
    obs = obs.merge(wide.reset_index(), on=["scenario_id", "tau"], how="left")

    # empty slot = a 'car' at the horizon, same speed, no TTC (nothing there)
    for slot in SLOTS:
        for col in [f"{slot}_{f}" for f in REL] + [f"{slot}_id"]:
            if col not in obs:
                obs[col] = np.nan
        side = slot.split("_")[0]
        obs[f"{slot}_dx"] = obs[f"{slot}_dx"].fillna(HORIZON_M if slot.endswith("ahead") else -HORIZON_M)
        obs[f"{slot}_dy"] = obs[f"{slot}_dy"].fillna({"same": 0.0, "left": -LANE_W, "right": LANE_W}[side])
        obs[[f"{slot}_dvx", f"{slot}_dvy"]] = obs[[f"{slot}_dvx", f"{slot}_dvy"]].fillna(0.0)
        obs[f"{slot}_ttc"] = obs[f"{slot}_ttc"].fillna(TTC_MAX)
        obs[f"{slot}_id"] = obs[f"{slot}_id"].fillna("")
    return obs[["scenario_id", "tau"] + FEATURES + [f"{s}_id" for s in SLOTS]]


def normalise(obs):
    """Map every feature to [-1, 1] with the FIXED bounds (values outside are clipped)."""
    out = obs[["scenario_id", "tau"]].copy()
    for f in FEATURES:
        lo, hi = bounds_of(f)
        out[f] = (2 * (obs[f] - lo) / (hi - lo) - 1).clip(-1, 1).astype("float32")
    return out


def denormalise(nobs):
    """Back from [-1, 1] to real units (exact inverse of normalise inside the bounds)."""
    out = nobs[["scenario_id", "tau"]].copy()
    for f in FEATURES:
        lo, hi = bounds_of(f)
        out[f] = lo + (nobs[f] + 1) * (hi - lo) / 2
    return out