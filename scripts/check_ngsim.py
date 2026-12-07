from pipeline.load_ngsim import load_ngsim

df = load_ngsim("data/raw/ngsim/us-101/ngsim_us-101.csv", "us-101")
print(df.shape)
print(df.head())
print(df.groupby("recording_id").size())
print(df[["t", "x", "y", "v", "a_raw", "length", "width"]].describe().T[["min", "max"]])