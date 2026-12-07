import numpy as np
import pandas as pd
from pathlib import Path

HIGHD_DIR = Path("data/raw/highd")
CLASS_CODE = {"Car": 2, "Truck": 3}      # same codes as NGSIM v_Class


def _markings(s):
    """'8.51;12.59;16.43' -> sorted array [8.51, 12.59, 16.43]"""
    return np.sort(np.array([float(v) for v in str(s).split(";")]))


def load_highd(rec, root=HIGHD_DIR):
    """Load one highD recording into the common schema (metres, seconds, centre, forward = +x)."""
    rid = f"{rec:02d}"
    meta = pd.read_csv(root / f"{rid}_recordingMeta.csv").iloc[0]
    tmeta = pd.read_csv(root / f"{rid}_tracksMeta.csv",
                        usecols=["id", "class", "drivingDirection"])
    tr = pd.read_csv(root / f"{rid}_tracks.csv",
                     usecols=["frame", "id", "x", "y", "width", "height",
                              "xVelocity", "xAcceleration", "precedingId", "followingId"])
    tr = tr.merge(tmeta, on="id", how="left")      # attach direction and class to every row

    fps = float(meta["frameRate"])
    upper = _markings(meta["upperLaneMarkings"])
    lower = _markings(meta["lowerLaneMarkings"])

    # 1. bounding-box corner -> vehicle centre
    xc = tr["x"] + tr["width"] / 2
    yc = tr["y"] + tr["height"] / 2

    # 2. mirror direction 1 so that forward is always +x
    fwd = (tr["drivingDirection"] == 2).to_numpy()
    sign = np.where(fwd, 1.0, -1.0)

    # 3. lateral: distance from the median-side marking, growing to the driver's right
    y = np.where(fwd, yc - lower[0], upper[-1] - yc)

    # 4. lane number: how many markings the centre has passed (1 = lane next to median)
    lane = np.where(fwd,
                    np.searchsorted(lower - lower[0], y),
                    np.searchsorted(upper[-1] - upper[::-1], y))

    # 5. ids unique across recordings; 0 means "no neighbour"
    prefix = f"highd_{rid}_"
    def nb(col):
        return np.where(tr[col] > 0, prefix + tr[col].astype(str), np.nan)

    out = pd.DataFrame({
        "source": "highd",
        "location": f"highd_loc{int(meta['locationId'])}",
        "recording_id": f"highd_{rid}",
        "vehicle_id": prefix + tr["id"].astype(str),
        "frame": tr["frame"],
        "t": tr["frame"] / fps,
        "x": sign * xc,
        "y": y,
        "v": sign * tr["xVelocity"],
        "a_raw": sign * tr["xAcceleration"],
        "length": tr["width"],             # highD 'width' = extent along x = car length
        "width": tr["height"],             # highD 'height' = extent along y = car width
        "lane": lane,
        "vclass": tr["class"].map(CLASS_CODE),
        "preceding_id": nb("precedingId"),
        "following_id": nb("followingId"),
    })
    return out.sort_values(["vehicle_id", "t"]).reset_index(drop=True)