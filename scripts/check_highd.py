from pipeline.load_highd import load_highd

df = load_highd(1)
print(df.shape)
print(df.head())
print(df[["t", "x", "y", "v", "a_raw", "length", "width"]].describe().T[["min", "max"]])
print("\nrows per lane:\n", df.groupby("lane").size())

g = df.groupby("vehicle_id")
print("\nnegative speeds:", (df["v"] < 0).sum())
print("backwards steps (> 0.5 m):", (g["x"].diff() < -0.5).sum())
print("time steps != 0.04 s:", (g["t"].diff().dropna().round(3) != 0.04).sum())
print("duplicate (vehicle, frame):", df.duplicated(["vehicle_id", "frame"]).sum())
print("unique vehicles:", df["vehicle_id"].nunique(), "(recordingMeta says 1047)")