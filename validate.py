"""Step 1 - check the arithmetic of "enough for everyone".

Runs towers with hand-written behaviour (no evolution yet) to show that:
  1) when everyone takes exactly 1 plate, nobody dies and the bottom floor gets its share;
  2) a few greedy AIs are enough to starve the bottom;
  3) every plate is accounted for (no food appears or disappears).

Output: a table in the terminal + results/validate_summary.csv + 2 PNG charts in results/.
"""
import argparse
import csv
import os
import time

import numpy as np

from sandbox10 import config as C
from sandbox10.common import make_seeds, setup_threads
from sandbox10.engine import simulate, check_conservation, T_KITCHEN, T_OVEREAT_LOSS, T_CAP_LOSS, \
    T_SPILLED, T_SPOILED, T_DESTROYED, T_STASH_LOST, T_LEFTOVER

G = 264  # genomes in the pool; every newcomer draws one at random


def pool(mix, rng):
    """mix: dict {policy_type: share}. Returns (W, gtype)."""
    gtype = np.zeros(G, dtype=np.int64)
    idx = rng.permutation(G)
    start = 0
    for ptype, share in mix.items():
        n = int(round(share * G))
        gtype[idx[start:start + n]] = ptype
        start += n
    gtype[idx[start:]] = list(mix.keys())[0]
    W = rng.normal(0.0, 0.7, size=(G, C.N_PARAMS))
    return W, gtype


SCENARIOS = [
    ("all_fair", "Everyone takes exactly 1 plate", {C.POLICY_FAIR: 1.0}),
    ("fair95_greedy5", "95% fair, 5% grabbers", {C.POLICY_FAIR: 0.95, C.POLICY_GREEDY: 0.05}),
    ("fair80_hoarder20", "80% fair, 20% hoarders", {C.POLICY_FAIR: 0.80, C.POLICY_HOARDER: 0.20}),
    ("all_hoarder", "Everyone hoards", {C.POLICY_HOARDER: 1.0}),
    ("all_greedy", "Everyone grabs", {C.POLICY_GREEDY: 1.0}),
    ("random_nn", "Random brains (not evolved)", {C.POLICY_NN: 1.0}),
]


def band(arr, lo, hi):
    return arr[lo:hi].sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--towers", type=int, default=60)
    ap.add_argument("--days", type=int, default=360)
    ap.add_argument("--seed", type=int, default=10)
    args = ap.parse_args()

    n_threads = setup_threads()
    print(f"Numba threads: {n_threads} | {C.FLOORS} floors x {C.PER_FLOOR} AIs | "
          f"{args.towers} towers x {args.days} days per scenario\n")
    prm = C.param_array()
    os.makedirs("results", exist_ok=True)
    rng = np.random.default_rng(args.seed)
    F = C.FLOORS
    b = [(0, F // 3), (F // 3, 2 * F // 3), (2 * F // 3, F)]
    rows, curves, death_curves = [], {}, {}
    all_ok = True

    # compile first, so the timing does not include compilation
    W0, g0 = pool({C.POLICY_FAIR: 1.0}, rng)
    simulate(prm, W0, g0, make_seeds(0, 2), 2)

    for key, label, mix in SCENARIOS:
        W, gtype = pool(mix, rng)
        seeds = make_seeds(args.seed * 1000 + len(rows), args.towers)
        t0 = time.perf_counter()
        out = simulate(prm, W, gtype, seeds, args.days)
        dt = time.perf_counter() - t0
        ok, d1, d2 = check_conservation(out)
        all_ok &= ok

        deaths = out["deaths_f"].sum(axis=0)
        ad = out["agentdays_f"].sum(axis=0)
        hungry = out["hungry_f"].sum(axis=0)
        arrive = out["arrive_f"].sum(axis=0) / (args.towers * args.days)
        Tt = out["totals"].sum(axis=0)
        waste = Tt[T_OVEREAT_LOSS] + Tt[T_CAP_LOSS] + Tt[T_SPILLED] + Tt[T_SPOILED] + Tt[T_DESTROYED] + Tt[T_STASH_LOST]
        row = dict(
            scenario=key, label=label,
            deaths_per_tower_year=deaths.sum() / args.towers * 360 / args.days,
            deaths_top=band(deaths, *b[0]), deaths_mid=band(deaths, *b[1]), deaths_bottom=band(deaths, *b[2]),
            hungry_pct_top=100 * band(hungry, *b[0]) / band(ad, *b[0]),
            hungry_pct_mid=100 * band(hungry, *b[1]) / band(ad, *b[1]),
            hungry_pct_bottom=100 * band(hungry, *b[2]) / band(ad, *b[2]),
            plates_at_floor1=arrive[0], plates_at_floor33=arrive[F // 2 - 1], plates_at_floor66=arrive[F - 1],
            waste_pct=100 * waste / Tt[T_KITCHEN], leftover_pct=100 * Tt[T_LEFTOVER] / Tt[T_KITCHEN],
            conservation_ok=ok, seconds=dt,
        )
        rows.append(row)
        curves[label] = arrive
        death_curves[label] = deaths / ad * 1000

    # ---- table ----
    print(f"{'Scenario':38s} {'deaths/yr':>13s} {'hungry% top/mid/bot':>22s} "
          f"{'plates at F1/F33/F66':>22s} {'wasted%':>9s} {'balance':>8s} {'sec':>6s}")
    for r in rows:
        print(f"{r['label']:38s} {r['deaths_per_tower_year']:13.1f} "
              f"{r['hungry_pct_top']:6.1f}/{r['hungry_pct_mid']:6.1f}/{r['hungry_pct_bottom']:6.1f}   "
              f"{r['plates_at_floor1']:6.1f}/{r['plates_at_floor33']:6.1f}/{r['plates_at_floor66']:6.1f}   "
              f"{r['waste_pct']:9.1f} {'OK' if r['conservation_ok'] else 'ERROR':>8s} {r['seconds']:6.2f}")

    with open("results/validate_summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---- charts ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        floors = np.arange(1, F + 1)
        fig, ax = plt.subplots(figsize=(10, 5.5))
        for label, c in curves.items():
            ax.plot(floors, c, label=label, lw=2)
        ax.plot(floors, 2 * (F - floors + 1), "k--", lw=1, label="Needed by the floors below")
        ax.set_xlabel("Floor")
        ax.set_ylabel("Plates left when the table arrives (daily mean)")
        ax.set_title("Food left as the table goes down")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig("results/validate_food_by_floor.png", dpi=130)
        fig, ax = plt.subplots(figsize=(10, 5.5))
        for label, c in death_curves.items():
            ax.plot(floors, c, label=label, lw=2)
        ax.set_xlabel("Floor")
        ax.set_ylabel("Deaths per 1000 AI-days")
        ax.set_title("Starvation by floor")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig("results/validate_deaths_by_floor.png", dpi=130)
    except ImportError:
        print("(matplotlib not installed: skipping charts)")

    print("\nFood balance:", "ALL OK" if all_ok else "ERROR - some plates are unaccounted for")
    print("Saved: results/validate_summary.csv, results/validate_food_by_floor.png, results/validate_deaths_by_floor.png")


if __name__ == "__main__":
    main()
