import pandas as pd
from pathlib import Path

raw = Path("data/raw")
for f in sorted(raw.rglob("*.csv")):
    # highD has 60 recordings with the same format; looking at recording 01 is enough
    if "highd" in f.parts and not f.name.startswith("01_"):
        continue
    df = pd.read_csv(f, nrows=5)
    print(f"\n=== {f}  ({f.stat().st_size/1e6:.0f} MB)")
    print(list(df.columns))
    print(df.head(3).to_string())

    # For the big combined NGSIM file: which locations does it contain?
    if "Location" in df.columns:
        locs = pd.read_csv(f, usecols=["Location"])["Location"].value_counts()
        print("\nLocation counts:\n", locs)