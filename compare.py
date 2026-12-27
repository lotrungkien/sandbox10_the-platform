"""Compare the phase B branches (mean over seeds, with the min-max range).

  python compare.py                 # reads runs/phaseB/*/metrics.csv
Output: runs/phaseB/compare_*.png + a summary table (also saved as compare_summary.txt).
"""
import csv
import glob
import os
import re

import numpy as np

ROOT = "runs/phaseB"
COLORS = {"control": "tab:gray", "talk": "tab:blue", "rule": "tab:green", "sharers": "tab:orange", "imposed": "tab:purple"}
LABELS = {"control": "Control", "talk": "Can talk", "rule": "Voted law", "sharers": "Sharing AIs added",
          "imposed": "Imposed 1-plate law"}


def load(path):
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]} if rows else None


def smooth(y, w=20):
    if len(y) < w:
        return y
    pad = np.concatenate([np.full(w - 1, y[0]), y])
    return np.convolve(pad, np.ones(w) / w, mode="valid")


def main():
    runs = {}
    for p in sorted(glob.glob(os.path.join(ROOT, "*_s*", "metrics.csv"))):
        mode = re.match(r"(.+)_s\d+$", os.path.basename(os.path.dirname(p))).group(1)
        d = load(p)
        if d is not None:
            runs.setdefault(mode, []).append(d)
    if not runs:
        raise SystemExit("No results in runs/phaseB yet")

    lines = ["Mean of the last 50 generations (min-max over seeds):", ""]
    keys = [("fit_mean", "lifetime (days)"), ("hungry_pct_bottom", "hungry% bottom third"),
            ("hungry_pct_mid", "hungry% middle third"), ("plates_reaching_bottom", "plates reaching floor 66"),
            ("waste_pct", "wasted%"), ("drains_per_tower_year", "drains/tower/year")]
    for mode in ("control", "talk", "rule", "imposed", "sharers"):
        if mode not in runs:
            continue
        lines.append(f"{LABELS[mode]} ({len(runs[mode])} seed)")
        for k, name in keys:
            v = [r[k][-50:].mean() for r in runs[mode]]
            lines.append(f"   {name:26s} {np.mean(v):8.2f}   ({min(v):.2f} - {max(v):.2f})")
        extra = {"rule": [("rule_share_cap1", "months with 1-plate law %"), ("rule_share_cap2", "months with 2-plate law %"),
                          ("rule_share_cap3", "months with 3-plate law %"), ("rule_share_nolimit", "months with no limit %")],
                 "talk": [("signal_info_bits", "information in signals (bits)")],
                 "sharers": [("sharers_pool_pct", "sharing AIs in the pool %")],
                 "imposed": [("rule_blocked_per_day", "blocked by law/AI/day")]}.get(mode, [])
        for k, name in extra:
            v = [r[k][-50:].mean() for r in runs[mode]]
            lines.append(f"   {name:26s} {np.mean(v):8.2f}   ({min(v):.2f} - {max(v):.2f})")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(ROOT, "compare_summary.txt"), "w", encoding="utf-8") as fh:
        fh.write(text)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    def band_plot(ax, key, title, ylabel):
        for mode, rs in runs.items():
            n = min(len(r[key]) for r in rs)
            ys = np.array([smooth(r[key][:n]) for r in rs])
            g = rs[0]["gen"][:n]
            ax.plot(g, ys.mean(0), color=COLORS[mode], lw=2, label=LABELS[mode])
            if len(rs) > 1:
                ax.fill_between(g, ys.min(0), ys.max(0), color=COLORS[mode], alpha=0.15)
        ax.set_title(title)
        ax.set_xlabel("Generation (after phase A)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    band_plot(axes[0, 0], "fit_mean", "Mean lifetime", "days")
    band_plot(axes[0, 1], "hungry_pct_bottom", "Hungry %, bottom third of the tower", "%")
    band_plot(axes[1, 0], "plates_reaching_bottom", "Plates reaching floor 66 per day", "plates")
    band_plot(axes[1, 1], "waste_pct", "Food wasted", "%")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "compare_main.png"), dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    if "rule" in runs:
        ax = axes[0]
        for k, name, c in (("cap1", "1 plate", "tab:green"), ("cap2", "2 plates", "tab:olive"),
                           ("cap3", "3 plates", "tab:orange"), ("nolimit", "no limit", "tab:red")):
            n = min(len(r[f"rule_share_{k}"]) for r in runs["rule"])
            y = np.mean([smooth(r[f"rule_share_{k}"][:n]) for r in runs["rule"]], axis=0)
            ax.plot(runs["rule"][0]["gen"][:n], y, color=c, lw=2, label=name)
        ax.set_title("Law in force (% of months)")
        ax.legend()
        ax.grid(alpha=0.3)
    if "talk" in runs:
        ax = axes[1]
        for i, r in enumerate(runs["talk"]):
            ax.plot(r["gen"], smooth(r["signal_info_bits"]), lw=2, label=f"seed {i + 1}")
        ax.set_title("Do the signals mean anything? (bits)")
        ax.legend()
        ax.grid(alpha=0.3)
    if "sharers" in runs:
        ax = axes[2]
        for i, r in enumerate(runs["sharers"]):
            ax.plot(r["gen"], r["sharers_pool_pct"], lw=2, label=f"seed {i + 1}")
        ax.set_title("Sharing AIs: do they spread? (% of pool)")
        ax.legend()
        ax.grid(alpha=0.3)
    for ax in axes:
        ax.set_xlabel("Generation (after phase A)")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "compare_modes.png"), dpi=120)
    plt.close(fig)
    print("Saved: runs/phaseB/compare_main.png, compare_modes.png, compare_summary.txt")


if __name__ == "__main__":
    main()
