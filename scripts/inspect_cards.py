import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

PLOT_DIR = Path("results/stage1")
CARDS = PLOT_DIR / "inspection"
CARDS.mkdir(parents=True, exist_ok=True)
LOG = PLOT_DIR / "visual_inspection_log.csv"

lib = pd.read_parquet("data/processed/stage1_9/scenario_library.parquet")
sc = pd.read_csv(PLOT_DIR / "screening_scenarios.csv")
fl = pd.read_csv(PLOT_DIR / "screening_cars.csv")

# ---------- 1. choose the 20 scenarios
def take(df, n, cat):
    d = df.sample(n, random_state=0) if len(df) > n else df
    return d.assign(category=cat)[["scenario_id", "category"]]

susp = sc[sc["on_ego_or_hazard"]].sort_values("longest_overlap_s", ascending=False)
others = sc[~sc["on_ego_or_hazard"]]
picked = [susp.head(6).assign(category="warning on ego/hazard (box overlap)")[["scenario_id", "category"]],
          take(others[others["kinds"].str.contains("acceleration")], 2, "surrounding car: acceleration > mu*g"),
          take(others[others["kinds"].str.contains("overlap") & ~others["kinds"].str.contains("acceleration")], 2,
               "surrounding car: box overlap"),
          take(others[others["kinds"] == "glitch frames"], 2, "surrounding car: glitch frames only")]
clean = lib[~lib["scenario_id"].isin(sc["scenario_id"])]
for (split, typ), n in {("train", "cut_in"): 2, ("train", "hard_braking"): 1, ("val", "cut_in"): 1,
                        ("val", "hard_braking"): 1, ("test_highd", "cut_in"): 1, ("test_highd", "hard_braking"): 1,
                        ("test_ngsim", "hard_braking"): 1}.items():
    picked.append(take(clean[(clean["split"] == split) & (clean["type"] == typ)], n, f"clean sample: {split} {typ}"))
pick = (pd.concat(picked).drop_duplicates("scenario_id")
        .merge(lib[["scenario_id", "split", "type", "source"]], on="scenario_id")
        .merge(sc[["scenario_id", "kinds"]], on="scenario_id", how="left").fillna({"kinds": "none"}))
print(pick[["scenario_id", "category", "split", "type"]].to_string(index=False))

# ---------- 2. one picture card per scenario
ids = pick["scenario_id"].tolist()
road = pd.read_parquet("data/processed/stage1_8/clips_road.parquet", filters=[("scenario_id", "in", ids)])
obs = pd.read_parquet("data/processed/stage1_8/obs_raw.parquet", columns=["scenario_id", "tau", "same_ahead_ttc"],
                      filters=[("scenario_id", "in", ids)])
for k, p in enumerate(pick.itertuples(), 1):
    d = road[road["scenario_id"] == p.scenario_id]
    bad = set(fl.loc[fl["scenario_id"] == p.scenario_id, "vehicle_id"])
    a = d[["vehicle_id", "tau", "x", "y", "length", "width"]]
    m = a.merge(a, on="tau", suffixes=("_1", "_2"))
    m = m[m["vehicle_id_1"] < m["vehicle_id_2"]]
    hit = m[((m["x_1"] - m["x_2"]).abs() < (m["length_1"] + m["length_2"]) / 2) &
            ((m["y_1"] - m["y_2"]).abs() < (m["width_1"] + m["width_2"]) / 2)]
    t_show = hit["tau"].min() if len(hit) else 0.0            # draw the boxes at the first overlap, else at the onset

    fig, ax = plt.subplots(2, 2, figsize=(16, 9))
    top, spd, lat, gap = ax[0, 0], ax[0, 1], ax[1, 0], ax[1, 1]
    for vid, v in d.groupby("vehicle_id"):
        role = v["role"].iloc[0]
        c = "C0" if role == "ego" else "C3" if role == "hazard" else ("darkorange" if vid in bad else "0.6")
        strong = role != "other" or vid in bad
        lw, al = (1.8, 0.9) if strong else (0.7, 0.45)
        top.plot(v["x"], v["y"], color=c, lw=lw, alpha=al)
        now = v[np.isclose(v["tau"], t_show)]
        if len(now):
            r = now.iloc[0]
            top.add_patch(plt.Rectangle((r["x"] - r["length"] / 2, r["y"] - r["width"] / 2), r["length"], r["width"],
                                        color=c, alpha=0.85))
        spd.plot(v["tau"], v["speed"], color=c, lw=lw, alpha=al)
        lat.plot(v["tau"], v["y"], color=c, lw=lw, alpha=al)
    top.invert_yaxis()
    top.set_title(f"view from above: paths over 5 s; boxes at tau = {t_show:+.2f} s"
                  + (" (FIRST BOX OVERLAP)" if len(hit) else " (onset)"), fontsize=9)
    top.set_xlabel("x [m]"); top.set_ylabel("y [m] (down = driver's right)")
    spd.set_title("speed of every car", fontsize=9); spd.set_ylabel("speed [m/s]")
    lat.set_title("sideways position of every car (steps = lane changes; spikes = tracking jumps)", fontsize=9)
    lat.set_ylabel("y [m]"); lat.invert_yaxis()
    e, h = d[d["role"] == "ego"].set_index("tau"), d[d["role"] == "hazard"].set_index("tau")
    g = (h["x"] - e["x"]) - (h["length"] + e["length"]) / 2
    gap.plot(g.index, g.values, color="C3", lw=2, label="gap from ego to hazard car (along the road) [m]")
    gap.axhline(0, color="k", lw=0.8)
    o = obs[obs["scenario_id"] == p.scenario_id].sort_values("tau")
    b = gap.twinx()
    b.plot(o["tau"], o["same_ahead_ttc"], color="k", lw=1, ls="--", label="TTC to the car ahead [s]")
    b.set_ylim(0, 10.5); b.set_ylabel("TTC [s] (10 = not closing)")
    gap.set_ylabel("gap [m]"); gap.set_title("ego and hazard car", fontsize=9)
    h1, l1 = gap.get_legend_handles_labels(); h2, l2 = b.get_legend_handles_labels()
    gap.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")
    for x in (spd, lat, gap):
        x.axvline(0, color="0.4", ls=":", lw=1); x.set_xlabel("time from onset [s]")
    fig.suptitle(f"[{k:02d}/20]  {p.scenario_id}  |  {p.split} · {p.type}  |  {p.category}\n"
                 f"warnings: {p.kinds}   (blue = ego, red = hazard, orange = flagged car, grey = other cars)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(CARDS / f"{k:02d}_{p.scenario_id}.png", dpi=110)
    plt.close(fig)
print(f"\n{len(pick)} cards saved in {CARDS}")

# ---------- 3. the empty rejection log (never overwritten once it exists)
if LOG.exists():
    print("log already exists, not overwritten:", LOG)
else:
    pick.assign(verdict="", problem="", car="", notes="")[
        ["scenario_id", "category", "split", "type", "kinds", "verdict", "problem", "car", "notes"]].to_csv(LOG, index=False)
    print("empty log created:", LOG)