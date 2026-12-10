import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import pipeline.hazards as hz

IN = Path("data/processed/stage1_4")
OUT = Path("data/processed/stage1_5")
PLOT_DIR = Path("results/stage1")
OUT.mkdir(parents=True, exist_ok=True)
B_WORST = 3.5          # m/s2: cutter assumed to brake this hard (proposal's hard-braking value)


def split_of(source, location):
    if source == "ngsim":
        return "test NGSIM"
    return "test highD 5-6" if location in ("highd_loc5", "highd_loc6") else "train highD 1-4"


files = [IN / "ngsim_geometry.parquet"] + sorted((IN / "highd").glob("highd_*.parquet"))
events, entries, brake_sens, stats = [], [], [], []
for f in files:
    df = pd.read_parquet(f)
    ev, st, en = hz.detect_hazards(df)                  # main detection: -3.5 m/s2, CUTIN_RULE
    events.append(ev); entries.append(en); stats.append({"file": f.stem, **st})
    # sensitivity check promised in proposal Appendix A.1: -3.0 and -4.0 m/s2
    dt, zone, span = hz._prepare(df)
    for thr in (-3.0, -4.0):
        hz.A_BRAKE = thr
        b = hz.detect_braking(df, dt, zone, span)
        b["threshold"] = thr
        brake_sens.append(b)
    hz.A_BRAKE = -3.5                                   # always restore the proposal value
    print(f"{f.stem} done", end="\r")

ev = pd.concat(events, ignore_index=True)
en = pd.concat(entries, ignore_index=True)
bs = pd.concat(brake_sens, ignore_index=True)
for d in (ev, en, bs):
    d["split"] = [split_of(s, l) for s, l in zip(d["source"], d["location"])]

# worst-case TTC: time to collision if the cutter brakes at B_WORST right at entry, ego keeps its speed
dv = en["v_lead"] - en["v_s"]
with np.errstate(invalid="ignore"):
    en["ttc_worst"] = np.where(en["gap"] > 0,
                               (dv + np.sqrt(dv ** 2 + 2 * B_WORST * en["gap"])) / B_WORST, np.nan)

ev.to_parquet(OUT / "events.parquet", index=False)          # accepted + rejected = the rejection log
en.to_parquet(OUT / "lane_entries.parquet", index=False)
ev[ev["status"] == "rejected"].to_csv(PLOT_DIR / "rejection_log.csv", index=False)
st = pd.DataFrame(stats)

print(f"\n\n===== EVENTS (braking -3.5 m/s2, cut-in rule = {hz.CUTIN_RULE}), by status =====")
print(pd.crosstab([ev["type"], ev["status"]], ev["split"], margins=True).to_string())
print("\n===== REJECTION REASONS =====")
print(ev[ev["status"] == "rejected"].groupby(["type", "reason"]).size().to_string())
print("\nlane entries: real", int(st["lane_entries"].sum()),
      "| flicker or aborted", int(st["entries_flicker_or_aborted"].sum()))

# ---------- braking: proposal threshold + sensitivity (Appendix A.1)
acc = ev[(ev["type"] == "hard_braking") & (ev["status"] == "accepted")]
brk = pd.DataFrame({
    "braking a <= -3.0 (sensitivity)": bs[(bs["threshold"] == -3.0) & (bs["status"] == "accepted")]
                                       .groupby("split").size(),
    "braking a <= -3.5 (PROPOSAL)": acc.groupby("split").size(),
    "braking a <= -4.0 (sensitivity)": bs[(bs["threshold"] == -4.0) & (bs["status"] == "accepted")]
                                       .groupby("split").size(),
}).T.fillna(0).astype(int)
brk["TOTAL"] = brk.sum(axis=1)
print("\n===== HARD BRAKING: proposal threshold and sensitivity =====")
print(brk.to_string())

# ---------- cut-ins: proposal definition + sensitivity + candidate refinements
clean = en[en["reason"] == ""]                                      # revised rule: includes speed floor
clean_any_speed = en[(en["reason"] == "") | en["reason"].str.startswith("ego below")]  
g = clean.groupby("split")
rows = {
    "TTC at entry < 1.0 s (sensitivity)": (clean_any_speed, clean_any_speed["ttc"] < 1.0),
    "TTC at entry < 1.5 s (PROPOSAL)": (clean_any_speed, clean_any_speed["ttc"] < 1.5),
    "TTC at entry < 2.0 s (sensitivity)": (clean_any_speed, clean_any_speed["ttc"] < 2.0),
    "min TTC within 3 s < 1.5 s": (clean_any_speed, clean_any_speed["min_ttc_3s"] < 1.5),
    "worst-case TTC < 1.5 s": (clean_any_speed, clean_any_speed["ttc_worst"] < 1.5),
    "headway < 0.5 s, no speed floor": (clean_any_speed, clean_any_speed["thw"] < 0.5),
    "headway < 0.5 s, ego >= 10 m/s (REVISED)": (clean, clean["thw"] < 0.5),
    "headway < 0.3 s, ego >= 10 m/s (sensitivity)": (clean, clean["thw"] < 0.3),
    "headway < 0.7 s, ego >= 10 m/s (sensitivity)": (clean, clean["thw"] < 0.7),
    "headway < 1.0 s, ego >= 10 m/s (sensitivity)": (clean, clean["thw"] < 1.0),
    "headway < 0.5 s, ego >= 8.33 m/s (30 km/h, Kruber)": (clean_any_speed, (clean_any_speed["thw"] < 0.5) & (clean_any_speed["v_s"] >= 8.33)),
    "headway < 0.5 s, ego >= 15 m/s (sensitivity)": (clean, (clean["thw"] < 0.5) & (clean["v_s"] >= 15)),
}
cut = pd.DataFrame({k: sel.groupby(tab["split"]).sum() for k, (tab, sel) in rows.items()}).T.astype(int)
cut["TOTAL"] = cut.sum(axis=1)
print("\n===== CUT-INS: proposal definition, sensitivity and candidate refinements (clean entries) =====")
print(cut.to_string())
print("clean lane entries:", g.size().to_dict())

# ---------- "too easy" check: of the selected cut-ins, how many become a real closing situation?
print("\n===== 'TOO EASY' CHECK: selected cut-ins whose actual lowest TTC within 3 s is below ... =====")
for name, sel in [("worst-case TTC < 1.5 s", clean["ttc_worst"] < 1.5),
                  ("headway at entry < 0.5 s", clean["thw"] < 0.5)]:
    s = clean[sel]
    print(f"\n{name}: {len(s)} cut-ins")
    for thr in (1.5, 2.0, 3.0, 5.0):
        n = int((s["min_ttc_3s"] < thr).sum())
        print(f"   actual min TTC < {thr} s: {n} ({100 * n / max(len(s), 1):.0f}%)")
    print(f"   never closing (min TTC = inf): {int(np.isinf(s['min_ttc_3s']).sum())}")

brk.to_csv(PLOT_DIR / "braking_thresholds.csv"); cut.to_csv(PLOT_DIR / "cutin_definitions.csv")

# ---------- plot: what clean lane entries look like at entry
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
for src in ["highd", "ngsim"]:
    c = clean[clean["source"] == src]
    ax[0].hist(c["ttc"].clip(upper=20), bins=80, alpha=0.6, label=src, density=True)
    ax[1].hist(c["ttc_worst"].clip(upper=10), bins=80, alpha=0.6, label=src, density=True)
    ax[2].hist(c["thw"].clip(upper=5), bins=80, alpha=0.6, label=src, density=True)
for a, title, thr in zip(ax, ["TTC at entry [s] (inf shown at 20)",
                              "worst-case TTC at entry [s] (cutter brakes 3.5 m/s2)",
                              "time headway at entry [s]"], [1.5, 1.5, 0.5]):
    a.axvline(thr, color="red", ls="--", lw=1); a.set_title(title, fontsize=10); a.legend(fontsize=8)
fig.tight_layout()
fig.savefig(PLOT_DIR / "cutin_entry_distributions.png", dpi=120)
print("plot saved:", PLOT_DIR / "cutin_entry_distributions.png")