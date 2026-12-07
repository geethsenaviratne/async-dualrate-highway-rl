import re
import numpy as np
import pandas as pd

FT = 0.3048   # feet -> metres
DT = 0.1      # NGSIM records at 10 Hz, so one frame = 0.1 s

# The two NGSIM releases spell some columns differently.
# Map every variant onto ONE spelling.
RENAME = {
    "v_length": "v_Length",      # I-80 spelling -> US-101 spelling
    "Preceeding": "Preceding",   # US-101 typo -> correct spelling
}

# Columns we actually need (after renaming)
NEEDED = ["Vehicle_ID", "Frame_ID", "Global_Time", "Local_X", "Local_Y",
          "v_Length", "v_Width", "v_Class", "v_Vel", "v_Acc", "Lane_ID",
          "Preceding", "Following"]


def _read(path):
    df = pd.read_csv(
        path,
        thousands=",",                                   # "2,060" -> 2060
        usecols=lambda c: RENAME.get(c, c) in NEEDED,    # skip unneeded columns
    )
    return df.rename(columns=RENAME)

def _add_period(df, path):
    m = re.search(r"trajectories-(\d{4})am", str(path))
    if m:                                  # old-style file: period in the name
        df["period"] = m.group(1)
    else:                                  # combined export: three periods in one file
        frame0 = df["Global_Time"] - df["Frame_ID"] * 100   # clock time of frame 0
        starts = np.sort(frame0.unique())
        print("periods found:", len(starts))                # expect 3
        df["period"] = frame0.map({s: f"p{i+1}" for i, s in enumerate(starts)})
    return df

def _make_ids(df, location):
    prefix = location + "_" + df["period"] + "_"
    df["vehicle_id"] = prefix + df["Vehicle_ID"].astype(str)

    # 0 means "no neighbour" -> NaN, otherwise same id format as vehicle_id
    df["preceding_id"] = np.where(df["Preceding"] > 0,
                                  prefix + df["Preceding"].astype(str), np.nan)
    df["following_id"] = np.where(df["Following"] > 0,
                                  prefix + df["Following"].astype(str), np.nan)
    return df

def load_ngsim(path, location):
    """Load one NGSIM file into the common schema (metres, seconds, x forward)."""
    df = _read(path)
    df = _add_period(df, path)
    df = _make_ids(df, location)

    out = pd.DataFrame({
        "source": "ngsim",
        "location": location,
        "recording_id": location + "_" + df["period"],
        "vehicle_id": df["vehicle_id"],
        "frame": df["Frame_ID"],
        "t": df["Frame_ID"] * DT,          # frames -> seconds
        "x": (df["Local_Y"] - df["v_Length"] / 2) * FT,   # front bumper -> vehicle centre
        "y": df["Local_X"] * FT,           # ACROSS the road
        "v": df["v_Vel"] * FT,             # ft/s -> m/s
        "a_raw": df["v_Acc"] * FT,         # ft/s² -> m/s² (noisy; comparison only)
        "length": df["v_Length"] * FT,
        "width": df["v_Width"] * FT,
        "lane": df["Lane_ID"],             # label, no conversion
        "vclass": df["v_Class"],           # 1 motorcycle, 2 car, 3 truck
        "preceding_id": df["preceding_id"],
        "following_id": df["following_id"],
    })

    stuck = (df["Local_Y"] == 0).to_numpy()
    out = out[~stuck]
    print(f"{location}: removed {stuck.sum()} rows stuck at Local_Y = 0 (entry glitch)")
    
    n_before = len(out)
    out = out.drop_duplicates(subset=["vehicle_id", "frame"])
    print(f"{location}: removed {n_before - len(out)} duplicate rows")

    out = out.sort_values(["vehicle_id", "t"]).reset_index(drop=True)
    return out