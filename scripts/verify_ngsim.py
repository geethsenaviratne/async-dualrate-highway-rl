import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from pipeline.load_ngsim import load_ngsim

FILES = {
    "us-101": "data/raw/ngsim/us-101/ngsim_us-101.csv",
    "i-80": "data/raw/ngsim/i-80/Next_Generation_Simulation_(NGSIM)_Vehicle_Trajectories_and_Supporting_Data_20261202.csv",
}
OUT_DIR = Path("data/processed")
PLOT_DIR = Path("results/stage1")
OUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)


def check(df, loc):
    print(f"\n========== {loc} ==========")
    g = df.groupby("vehicle_id")

    # 1. Time step: every consecutive pair of rows of one car should be 0.1 s apart
    dt = g["t"].diff().dropna().round(3)
    print("1. time steps != 0.1 s:", (dt != 0.1).sum(), "of", len(dt))

    # 2. Direction: x should not go backwards (allow 0.5 m of tracking noise)
    dx = g["x"].diff().dropna()
    print("2. backwards steps (> 0.5 m):", (dx < -0.5).sum())

    # 3. Glitch rows stuck at x = 0
    print("3. rows with x == 0:", (df["x"] == 0).sum(),
          "| vehicles affected:", df.loc[df["x"] == 0, "vehicle_id"].nunique())

    # 4. Uniqueness and order
    print("4. duplicate (vehicle, frame):", df.duplicated(["vehicle_id", "frame"]).sum(),
          "| sorted in time:", g["t"].is_monotonic_increasing.all())

    # 5. Size summary
    print("5. vehicles:", df["vehicle_id"].nunique(), "| rows:", len(df))
    print("   lanes:", sorted(df["lane"].unique()))


def plot_one_vehicle(df, loc):
    # pick the car with the hardest recorded braking, so the plot is interesting
    vid = df.loc[df["a_raw"].idxmin(), "vehicle_id"]
    car = df[df["vehicle_id"] == vid]

    fig, ax = plt.subplots(4, 1, figsize=(9, 10))
    ax[0].plot(car["t"], car["x"]);      ax[0].set_ylabel("x [m]")
    ax[1].plot(car["t"], car["v"]);      ax[1].set_ylabel("v [m/s]")
    ax[2].plot(car["t"], car["a_raw"]);  ax[2].set_ylabel("a_raw [m/s²]")
    ax[2].set_xlabel("t [s]")
    for lane, grp in df.sample(200_000, random_state=0).groupby("lane"):
        ax[3].hist(grp["y"], bins=200, alpha=0.6, label=f"lane {lane}")
    ax[3].set_xlabel("y [m] (lateral)"); ax[3].legend(fontsize=7, ncol=4)
    fig.suptitle(f"{loc}: vehicle {vid}")
    fig.tight_layout()
    out = PLOT_DIR / f"ngsim_{loc}_check.png"
    fig.savefig(out, dpi=120)
    print("   plot saved:", out)


frames = []
for loc, path in FILES.items():
    df = load_ngsim(path, loc)
    check(df, loc)
    plot_one_vehicle(df, loc)
    frames.append(df)

all_ngsim = pd.concat(frames, ignore_index=True)
all_ngsim.to_parquet(OUT_DIR / "ngsim_common.parquet", index=False)
print("\nSaved", OUT_DIR / "ngsim_common.parquet", "rows:", len(all_ngsim))