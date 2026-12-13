"""Step 1.9: final data splits, always by WHOLE recording (never by single scenario);
the validation set is drawn from the training locations (proposal 3.2.4)."""
import numpy as np
import pandas as pd

VAL_RATE = 0.20                 # share of each training location's recordings that go to validation
VAL_SHARE = (0.15, 0.25)        # validation must hold 15-25 % of the training scenarios AND of the braking ones
SEEDS = range(1000)             # first seed that meets both conditions is used (reproducible)
NAMES = {"train highD 1-4": "train", "test highD 5-6": "test_highd", "test NGSIM": "test_ngsim"}


def recording_table(train):
    """One row per training recording: its location, number of scenarios and of braking scenarios."""
    return (train.groupby(["location", "recording_id"])
            .agg(n=("scenario_id", "size"), n_brake=("type", lambda t: int((t == "hard_braking").sum())))
            .reset_index())


def pick_validation(train):
    """Choose validation recordings: VAL_RATE of each location's recordings (at least 1), drawn at random,
    first seed whose draw holds VAL_SHARE of all training scenarios and of the braking ones."""
    recs = recording_table(train)
    total, total_b = recs["n"].sum(), recs["n_brake"].sum()
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        val = []
        for _, g in recs.groupby("location"):
            k = max(1, int(round(VAL_RATE * len(g))))
            val += list(rng.choice(g["recording_id"].to_numpy(), size=k, replace=False))
        v = recs[recs["recording_id"].isin(val)]
        share, share_b = v["n"].sum() / total, v["n_brake"].sum() / max(total_b, 1)
        if VAL_SHARE[0] <= share <= VAL_SHARE[1] and VAL_SHARE[0] <= share_b <= VAL_SHARE[1]:
            return sorted(val), seed
    raise RuntimeError("no seed met the validation conditions")


def assign_splits(scen, val_recordings):
    """Final split per scenario: train / val / test_highd / test_ngsim."""
    out = scen.copy()
    out["split_final"] = out["split"].map(NAMES)
    out.loc[out["recording_id"].isin(val_recordings) & (out["split_final"] == "train"), "split_final"] = "val"
    return out