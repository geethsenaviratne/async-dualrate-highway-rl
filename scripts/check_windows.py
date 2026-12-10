import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from pathlib import Path

PLOT_DIR = Path("results/stage1")
clips = pd.read_parquet("data/processed/stage1_6/clips.parquet")
scen = pd.read_parquet("data/processed/stage1_6/scenarios.parquet")
ok = scen[scen["status"] == "accepted"]

# ---------- where are the glitches?
print("share of rows with a glitch, by role:")
print(clips.groupby("role")["glitch"].mean().round(4).to_string())
g = clips[clips["glitch"]].groupby("scenario_id")["role"].agg(
    lambda r: "ego or hazard car" if r.isin(["ego", "hazard"]).any() else "surrounding cars only")
g = g.to_frame("where").join(ok.set_index("scenario_id")[["type", "source"]])
print("\nscenarios with a glitch, by where it is:")
print(pd.crosstab([g["type"], g["source"]], g["where"]).to_string())

# ---------- plot one scenario of each kind
picks = [ok[(ok["type"] == t) & (ok["source"] == s)].sample(1, random_state=1).iloc[0]
         for t in ["hard_braking", "cut_in"] for s in ["highd", "ngsim"]]
colour = {"ego": "C0", "hazard": "C3", "other": "0.6"}
fig, ax = plt.subplots(2, 4, figsize=(20, 8))
for k, s in enumerate(picks):
    c = clips[clips["scenario_id"] == s["scenario_id"]]
    ego0 = c[(c["role"] == "ego") & (c["tau"] == 0)].iloc[0]
    top, bot = ax[0, k], ax[1, k]
    for vid, v in c.groupby("vehicle_id"):
        role = v["role"].iloc[0]
        top.plot(v["x"] - ego0["x"], v["y"], color=colour[role],
                 lw=2 if role != "other" else 1, alpha=0.9 if role != "other" else 0.4)
        now = v[v["tau"] == 0]
        if len(now):
            r = now.iloc[0]
            top.add_patch(Rectangle((r["x"] - ego0["x"] - r["length"] / 2, r["y"] - r["width"] / 2),
                                    r["length"], r["width"], color=colour[role], alpha=0.8))
    top.set_title(f"{s['type']} · {s['source']} · {s['split']}\n{s['scenario_id']}\n"
                  f"{s['n_others_kept']} surrounding cars (found {s['n_others_found']})", fontsize=9)
    top.set_xlabel("x from ego at onset [m]"); top.set_ylabel("y [m]")
    for role in ["ego", "hazard"]:
        v = c[c["role"] == role]
        bot.plot(v["tau"], v["v_s"], color=colour[role], lw=2, label=role)
    bot.axvline(0, color="0.4", ls=":", lw=1)
    bot.set_xlabel("time from onset [s]"); bot.set_ylabel("speed [m/s]"); bot.legend(fontsize=8)
fig.tight_layout()
fig.savefig(PLOT_DIR / "windows_examples.png", dpi=120)
print("\nplot saved:", PLOT_DIR / "windows_examples.png")