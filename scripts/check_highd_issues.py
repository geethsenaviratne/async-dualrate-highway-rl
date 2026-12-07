import pandas as pd
from pipeline.load_highd import HIGHD_DIR

def load(rec):
    df = pd.read_parquet(f"data/processed/highd/highd_{rec:02d}.parquet")
    meta = pd.read_csv(HIGHD_DIR / f"{rec:02d}_tracksMeta.csv",
                       usecols=["id", "drivingDirection"])
    df["id"] = df["vehicle_id"].str.split("_").str[-1].astype(int)
    return df.merge(meta, on="id")

print("===== 1. NEGATIVE SPEEDS =====")
for rec in [25, 26, 36, 58]:
    df = load(rec)
    neg = df[df["v"] < 0]
    print(f"rec {rec}: {len(neg)} rows | {neg['vehicle_id'].nunique()} vehicles | "
          f"min v = {neg['v'].min():.3f} m/s | rows below -0.5 m/s: {(neg['v'] < -0.5).sum()} | "
          f"median speed of those vehicles: {df[df['vehicle_id'].isin(neg['vehicle_id'])]['v'].median():.2f} m/s")

print("\n===== 2. LANES =====")
for rec in [1, 26, 58, 59, 60]:
    df = load(rec)
    rmeta = pd.read_csv(HIGHD_DIR / f"{rec:02d}_recordingMeta.csv").iloc[0]
    print(f"\nrec {rec} | upper markings: {rmeta['upperLaneMarkings']} | "
          f"lower markings: {rmeta['lowerLaneMarkings']}")
    print(df.groupby(["drivingDirection", "lane"])["y"]
            .agg(rows="size", y_min="min", y_max="max").round(2).to_string())