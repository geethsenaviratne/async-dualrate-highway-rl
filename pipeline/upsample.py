"""Step 1.7: C2 cubic-spline upsampling of every clip to 100 Hz, from positions smoothed as in step 1.3."""
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from pipeline.smooth import DT, SIGMA_S

HZ = 100
H = 1.0 / HZ                                        # 0.01 s, the simulator step
TAU = np.round(np.arange(-2.0, 3.0 + 1e-9, H), 2)    # 501 time points in every clip
MARGIN_S = 1.0          # s    data used on each side of the clip, so the spline ends are not distorted
MIN_POINTS = 4          #      a car needs at least this many recorded points to be splined
V_HEADING = 0.5         # m/s  below this speed the heading is held (direction of a stopped car is undefined)
MU, G = 0.8, 9.81       #      proposal: friction limit mu*g on dry asphalt (quality flag only)


def _smooth_keep_motion(x, sig):
    """Gaussian smoothing with point-reflection padding: beyond its first and last point the car keeps
    moving the same way, so the smoothing does not invent a stop (mode='nearest' alone would hold the
    last position, which looks like a hard brake at every trajectory end)."""
    n = min(len(x) - 1, int(4 * sig) + 1)
    if n < 1:
        return x.astype(float)
    left = 2 * x[0] - x[1:n + 1][::-1]               # mirror the first n points through the first point
    right = 2 * x[-1] - x[-n - 1:-1][::-1]           # mirror the last n points through the last point
    xp = np.concatenate([left, x, right])
    return gaussian_filter1d(xp, sig, mode="nearest")[n:n + len(x)]

def smooth_positions(traj, source):
    """Gaussian-smooth x and y of every car over its WHOLE trajectory, with the step 1.3 sigma.
    Returns {vehicle_id: (t, x_smooth, y_smooth, x_raw)}."""
    sig = SIGMA_S[source] / DT[source]
    out = {}
    for vid, g in traj.groupby("vehicle_id", sort=False):
        g = g.sort_values("t")
        x, y = g["x"].to_numpy(), g["y"].to_numpy()
        out[vid] = (g["t"].to_numpy(), _smooth_keep_motion(x, sig), _smooth_keep_motion(y, sig), x)
    return out


def upsample_scenario(clip, s, sm):
    """clip = native-rate rows of one scenario (step 1.6); s = its scenario row; sm = smoothed trajectories.
    Returns (100 Hz rows, quality-check rows)."""
    t0, rows, qc = s["t_onset"], [], []
    for vid, v in clip.groupby("vehicle_id", sort=False):
        v = v.sort_values("t")
        info = {"scenario_id": s["scenario_id"], "vehicle_id": vid, "role": v["role"].iloc[0], "source": s["source"]}
        t, xs, ys, xr = sm[vid]
        lo, hi = v["t"].min(), v["t"].max()                   # where this car is visible inside the clip
        m = (t >= lo - MARGIN_S) & (t <= hi + MARGIN_S)
        if m.sum() < MIN_POINTS:
            qc.append({**info, "dropped": True})
            continue
        tk = t[m]
        tg = t0 + TAU
        tg = tg[(tg >= lo - 1e-6) & (tg <= hi + 1e-6)]           # 100 Hz grid, only while the car is visible
        cx, cy = CubicSpline(tk, xs[m]), CubicSpline(tk, ys[m])  # C2: position, speed, acceleration continuous
        vx, vy, ax, ay = cx(tg, 1), cy(tg, 1), cx(tg, 2), cy(tg, 2)
        speed = np.hypot(vx, vy)
        heading = pd.Series(np.where(speed >= V_HEADING, np.arctan2(vy, vx), np.nan)).ffill().bfill().fillna(0.0)
        k = np.clip(np.searchsorted(v["t"].to_numpy(), tg + 1e-6, side="right") - 1, 0, len(v) - 1)
        rows.append(pd.DataFrame({
            "scenario_id": s["scenario_id"], "vehicle_id": vid, "role": info["role"],
            "tau": np.round(tg - t0, 2), "x": cx(tg), "y": cy(tg), "vx": vx, "vy": vy, "speed": speed,
            "heading": heading.to_numpy(), "ax": ax, "ay": ay,
            "lane": v["lane"].to_numpy()[k],                      # lane: last recorded value (no interpolation)
            "length": v["length"].iloc[0], "width": v["width"].iloc[0]}))

        # quality check (proposal step 5): spline vs linear interpolation of the raw positions, same grid
        al = np.diff(np.interp(tg, tk, xr[m]), 2) / H ** 2
        tn = v["t"].to_numpy()
        qc.append({**info, "dropped": False, "n_100hz": len(tg),
                   "spline_peak_a": np.abs(ax).max(),
                   "linear_peak_a": np.abs(al).max() if len(al) else np.nan,
                   "spline_peak_j": np.abs(cx(tg, 3)).max(),
                   "linear_peak_j": np.abs(np.diff(al) / H).max() if len(al) > 1 else np.nan,
                   "rmse_a_vs_step13": np.sqrt(np.nanmean((cx(tn, 2) - v["a_s"].to_numpy()) ** 2)),
                   "rmse_speed_vs_step13": np.sqrt(np.nanmean((np.hypot(cx(tn, 1), cy(tn, 1)) - v["v_s"].to_numpy()) ** 2)),
                   "peak_total_a": np.hypot(ax, ay).max()})
    return rows, qc