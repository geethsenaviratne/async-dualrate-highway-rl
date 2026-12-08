import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d

DT = {"ngsim": 0.1, "highd": 0.04}     # time step of each dataset, seconds

A_MAX = 10.0        # m/s2: no real car changes speed faster than this (tyre grip ~9-10)
WIN_S = 0.5         # s: window in which the speed range is checked
MIN_SPEED = -0.5    # m/s: below this is not jitter, it is a tracking error
A_UP_MAX = 5.0      # m/s2: no ordinary road vehicle speeds UP faster than this

def _vehicle_blocks(df):
    """(start, end) row positions of each vehicle. df must be sorted by vehicle_id, t."""
    vid = df["vehicle_id"].to_numpy()
    cut = np.flatnonzero(vid[1:] != vid[:-1]) + 1
    bounds = np.concatenate([[0], cut, [len(vid)]])
    return zip(bounds[:-1], bounds[1:])


def _dt(df):
    sources = df["source"].unique()
    assert len(sources) == 1, "process one dataset at a time"
    return DT[sources[0]]


def flag_glitches(df):
    """True for frames whose raw speed is physically impossible.

    1. speed range within any WIN_S window > A_MAX * WIN_S   (jumps and dropouts)
    2. speed INCREASE across a WIN_S window > A_UP_MAX * WIN_S (upward spikes)
    3. speed below MIN_SPEED
    """
    dt = _dt(df)
    n = int(round(WIN_S / dt)) + 1                 # samples spanning WIN_S seconds
    k = n - 1                                      # lag between window ends
    v = df["v"].to_numpy(dtype=float)
    bad = v < MIN_SPEED
    for s, e in _vehicle_blocks(df):
        seg = v[s:e]
        rng = (maximum_filter1d(seg, n, mode="nearest")
               - minimum_filter1d(seg, n, mode="nearest"))
        bad[s:e] |= rng > A_MAX * WIN_S
        if e - s > k:
            rise = seg[k:] - seg[:-k]                          # change across each window
            start = np.zeros(e - s)
            start[: len(rise)] = rise > A_UP_MAX * WIN_S       # window starts that rise too fast
            bad[s:e] |= np.convolve(start, np.ones(n))[: e - s] > 0   # flag the whole window
    return bad


def smooth_kinematics(df, sigma_s):
    """Smoothed speed v_s, acceleration a_s and jerk j_s for every vehicle.

    sigma_s: width of the Gaussian in SECONDS.
    Returns a DataFrame with columns v_s, a_s, j_s on the same index as df.
    """
    dt = _dt(df)
    sigma = sigma_s / dt                           # seconds -> samples
    v = df["v"].to_numpy(dtype=float)
    v_s = np.full(len(v), np.nan)
    a_s = np.full(len(v), np.nan)
    j_s = np.full(len(v), np.nan)
    for s, e in _vehicle_blocks(df):
        vs = gaussian_filter1d(v[s:e], sigma, mode="nearest")
        v_s[s:e] = vs
        if e - s >= 3:
            a = np.gradient(vs, dt)
            a_s[s:e] = a
            j_s[s:e] = np.gradient(a, dt)
    return pd.DataFrame({"v_s": v_s, "a_s": a_s, "j_s": j_s}, index=df.index)

SIGMA_S = {"ngsim": 0.4, "highd": 0.25}    # chosen in step 1.3 (see sensitivity table)


def near_flag(flag, df, seconds):
    """True if a flagged frame of the same vehicle lies within +-seconds."""
    n = 2 * int(round(seconds / _dt(df))) + 1
    f = np.asarray(flag, dtype=np.uint8)
    out = np.zeros(len(f), dtype=bool)
    for s, e in _vehicle_blocks(df):
        out[s:e] = maximum_filter1d(f[s:e], n, mode="constant") > 0
    return out


def add_kinematics(df):
    """Return df with v_s, a_s, j_s (dataset-specific sigma) and a glitch flag added."""
    k = smooth_kinematics(df, SIGMA_S[df["source"].iloc[0]])
    out = df.join(k)
    out["glitch"] = flag_glitches(df)
    return out