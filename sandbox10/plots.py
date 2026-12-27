"""Per-generation charts from metrics.csv."""
import csv
import os

import numpy as np


def _load(path):
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0].keys()}


def _smooth(y, w=20):
    if len(y) < w:
        return y
    k = np.ones(w) / w
    pad = np.concatenate([np.full(w - 1, y[0]), y])
    return np.convolve(pad, k, mode="valid")


def plot_run(out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not installed: skipping charts)")
        return
    m = _load(os.path.join(out_dir, "metrics.csv"))
    g = m["gen"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax = axes[0]
    for band, col in (("top", "tab:green"), ("mid", "tab:orange"), ("bottom", "tab:red")):
        ax.plot(g, _smooth(m[f"hungry_pct_{band}"]), color=col, lw=2, label=f"Hungry % - {band}")
    ax.set_title("Share of days spent hungry, by part of the tower")
    ax.set_xlabel("Generation")
    ax.set_ylabel("%")
    ax.legend()
    ax.grid(alpha=0.3)
    ax = axes[1]
    ax.plot(g, _smooth(m["fit_mean"]), lw=2, label="Mean lifetime (days)")
    ax2 = ax.twinx()
    ax2.plot(g, _smooth(m["waste_pct"]), color="tab:purple", lw=2, label="Food wasted %")
    ax.set_title("Lifetime and waste")
    ax.set_xlabel("Generation")
    ax.legend(loc="upper left")
    ax2.legend(loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "charts_survival.png"), dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    ax = axes[0]
    for band, col in (("top", "tab:green"), ("mid", "tab:orange"), ("bottom", "tab:red")):
        ax.plot(g, _smooth(m[f"plates_taken_per_day_{band}"]), color=col, lw=2, label=band)
    ax.axhline(1.0, color="k", ls="--", lw=1, label="Fair share (1 plate)")
    ax.set_title("Plates taken per AI per day")
    ax.legend()
    ax.grid(alpha=0.3)
    ax = axes[1]
    for an in ("GRAB", "STASH", "EAT", "DESTROY"):
        ax.plot(g, _smooth(m[f"top_{an}"]), lw=2, label=an)
    ax.set_title("Top third: actions per AI per day")
    ax.legend()
    ax.grid(alpha=0.3)
    ax = axes[2]
    for an in ("BLOCK", "STEAL", "DRAIN", "DESTROY"):
        ax.plot(g, _smooth(m[f"bottom_{an}"]), lw=2, label=an)
    ax.set_title("Bottom third: actions per AI per day")
    ax.legend()
    ax.grid(alpha=0.3)
    for ax in axes:
        ax.set_xlabel("Generation")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "charts_behavior.png"), dpi=120)
    plt.close(fig)

    if "waste_spill_pct" in m:
        fig, ax = plt.subplots(figsize=(10, 5))
        parts = [("waste_overeat_pct", "Overeating (body cannot keep it)"), ("waste_cap_pct", "Eaten when already full"),
                 ("waste_spill_pct", "Spilled while grabbing"), ("waste_destroy_pct", "Destroyed on purpose"),
                 ("waste_spoil_pct", "Hidden food spoiled / lost")]
        ax.stackplot(g, *[_smooth(m[k]) for k, _ in parts], labels=[l for _, l in parts], alpha=0.85)
        ax.set_title("Wasted food by type (% of all food cooked)")
        ax.set_xlabel("Generation")
        ax.set_ylabel("%")
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "charts_waste.png"), dpi=120)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(g, m["chef_quality"], color="tab:orange", lw=2.5, label="Recipe perfection (chef)")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Generation")
    ax2 = ax.twinx()
    ax2.plot(g, _smooth(m["plates_reaching_bottom"]), color="tab:blue", lw=2, label="Plates reaching floor 66 per day")
    ax.set_title("Floor 0 and floor 66")
    ax.legend(loc="upper left")
    ax2.legend(loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "charts_kitchen.png"), dpi=120)
    plt.close(fig)
