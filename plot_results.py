"""Draw the charts in docs/ from the files in results/ (python plot_results.py)."""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    with open(os.path.join(HERE, "results", name), encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def smooth(y, w=20):
    return np.convolve(np.concatenate([np.full(w - 1, y[0]), y]), np.ones(w) / w, mode="valid")


os.makedirs(os.path.join(HERE, "docs"), exist_ok=True)
a = load("phaseA_metrics.csv")
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
parts = [("waste_overeat_pct", "overeating", "#e9b44c"), ("waste_cap_pct", "eaten when already full", "#d98032"),
         ("waste_spill_pct", "spilled while grabbing", "#9fb3c8"), ("waste_destroy_pct", "destroyed on purpose", "#b23a48"),
         ("waste_spoil_pct", "hidden food spoiled", "#6b705c")]
ax[0].stackplot(a["gen"] + 1, *[a[k] for k, _, _ in parts], labels=[n for _, n, _ in parts], colors=[c for *_, c in parts])
ax[0].set(xscale="log", xlim=(1, 1500), ylim=(0, 100), title="Wasted food, % of everything cooked", xlabel="generation (log scale)")
ax[0].legend(loc="upper left", fontsize=8, ncol=2)
for b, n, c in (("top", "floors 1-22", "#d98032"), ("mid", "floors 23-44", "#7a8fa6"), ("bottom", "floors 45-66", "#1d3557")):
    ax[1].plot(a["gen"] + 1, a[f"plates_taken_per_day_{b}"], lw=2, label=n, color=c)
ax[1].axhline(1, color="k", ls="--", lw=1, label="fair share")
ax[1].set(xscale="log", xlim=(1, 1500), title="Plates taken per AI per day", xlabel="generation (log scale)")
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "docs", "phaseA.png"), dpi=120)

fig, ax = plt.subplots(2, 3, figsize=(14, 6), sharex=True, gridspec_kw=dict(height_ratios=(1, 1.2)))
laws = (("cap1", "1 plate", "#2a9d8f"), ("cap2", "2 plates", "#8ab17d"), ("cap3", "3 plates", "#e76f51"), ("nolimit", "no limit", "#adb5bd"))
for i, s in enumerate((2, 3, 1)):
    r = load(f"rule_s{s}_metrics.csv")
    ax[0, i].stackplot(r["gen"], *[r[f"rule_share_{k}"] for k, _, _ in laws], labels=[n for _, n, _ in laws], colors=[c for *_, c in laws])
    ax[0, i].set(title=f"Run {i + 1} in the video (seed {s})", ylim=(0, 100), xlim=(0, 799))
    ax[1, i].plot(r["gen"], smooth(r["fit_mean"]), color="#1d3557", lw=2)
    ax[1, i].set(ylim=(18, 36), xlabel="generation after phase A")
    ax[1, i].grid(alpha=0.3)
ax[0, 0].set_ylabel("law in force, % of months")
ax[1, 0].set_ylabel("mean lifetime, days")
ax[0, 0].legend(loc="lower right", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "docs", "votes.png"), dpi=120)
print("Saved docs/phaseA.png and docs/votes.png")
