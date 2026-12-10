import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import pipeline.hazards as hz

PLOT_DIR = Path("results/stage1")
tests = {"highD 12": "data/processed/stage1_4/highd/highd_12.parquet",
         "NGSIM": "data/processed/stage1_4/ngsim_geometry.parquet"}

print("cut-in rule:", hz.CUTIN_RULE)
data, all_ev = {}, []
for name, path in tests.items():
    df = pd.read_parquet(path)
    ev, st, _ = hz.detect_hazards(df)
    data[name] = df
    all_ev.append(ev.assign(test=name))
    print(f"\n===== {name} =====")
    print("lane entries:", st)
    print(ev.groupby(["type", "status"]).size().to_string())
    rej = ev[ev["status"] == "rejected"]
    if len(rej):
        print("rejection reasons:\n" + rej.groupby(["type", "reason"]).size().to_string())
ev = pd.concat(all_ev, ignore_index=True)
print("\nexample accepted events:")
print(ev[ev["status"] == "accepted"].groupby("type").head(3)
      [["type", "hazard_vehicle", "ego_vehicle", "t_onset", "v_hazard", "v_ego", "a_min",
        "ttc_entry", "thw_entry", "gap_entry", "from_lane", "to_lane"]].round(2).to_string(index=False))

# ---------- plot 3 accepted braking + 3 accepted cut-ins
fig, ax = plt.subplots(2, 3, figsize=(16, 7.5))
for r, typ in enumerate(["hard_braking", "cut_in"]):
    acc = ev[(ev["type"] == typ) & (ev["status"] == "accepted")]
    for c, (_, e) in enumerate(acc.sample(min(3, len(acc)), random_state=0).iterrows()):
        df = data[e["test"]]
        a = ax[r, c]
        if typ == "hard_braking":
            car = df[(df["vehicle_id"] == e["hazard_vehicle"]) & df["t"].between(e["t_onset"] - 4, e["t_onset"] + 5)]
            tt = car["t"] - e["t_onset"]
            a.plot(tt, car["v_s"], color="C0", lw=2); a.set_ylabel("speed [m/s]", color="C0")
            b = a.twinx(); b.plot(tt, car["a_s"], color="C3"); b.axhline(-3.5, color="C3", ls="--", lw=1)
            b.set_ylabel("accel [m/s2]", color="C3")
            a.set_title(f"BRAKING {e['hazard_vehicle']}\nmin {e['a_min']:.1f} m/s2", fontsize=9)
        else:
            ego = df[(df["vehicle_id"] == e["ego_vehicle"]) & df["t"].between(e["t_onset"] - 4, e["t_onset"] + 5)]
            cut = df[(df["vehicle_id"] == e["hazard_vehicle"]) & df["t"].between(e["t_onset"] - 4, e["t_onset"] + 5)]
            a.plot(ego["t"] - e["t_onset"], ego["lane"], color="C0", lw=2, label="ego lane")
            a.plot(cut["t"] - e["t_onset"], cut["lane"], color="C1", lw=2, ls="--", label="cutter lane")
            a.set_ylabel("lane"); a.legend(fontsize=7, loc="upper left")
            b = a.twinx()
            b.plot(ego["t"] - e["t_onset"], ego["ttc"].clip(upper=6), color="C3", label="ego TTC")
            b.axhline(1.5, color="C3", ls="--", lw=1); b.set_ylabel("TTC [s] (clip 6)", color="C3")
            a.set_title(f"CUT-IN {e['hazard_vehicle']} -> in front of {e['ego_vehicle']}\n"
                        f"THW at entry {e['thw_entry']:.2f} s, TTC {e['ttc_entry']:.2f} s, "
                        f"gap {e['gap_entry']:.1f} m", fontsize=9)
        a.axvline(0, color="0.4", lw=1, ls=":")
        a.set_xlabel("time from onset [s]")
fig.tight_layout()
fig.savefig(PLOT_DIR / "hazards_examples.png", dpi=120)
print("plot saved:", PLOT_DIR / "hazards_examples.png")