"""Step 2 - phase A (Acts 1-3 of the video): evolve the prisoners, and the chef.

The only reward for a prisoner is the number of days it survives.
Each generation: 60 towers x 360 days (12 months). A checkpoint is saved every 25 generations; runs can be resumed.

  python evolve.py                     # default: 1500 generations -> runs/phaseA
  python evolve.py --resume            # continue from the newest checkpoint
  python evolve.py --no-chef --out runs/phaseA_nochef   # control: switch off the chef's effect
"""
import argparse
import csv
import glob
import os
import time

import numpy as np

from sandbox10 import config as C
from sandbox10.chef import Chef
from sandbox10.common import make_seeds, setup_threads
from sandbox10.engine import simulate
from sandbox10.evo import init_pool, fitness, next_gen, metrics
from sandbox10.plots import plot_run


def save_ckpt(path, gen, W_eval, W_next, fit, chef):
    # W_eval: the population that ran this generation (used by story.py); W: the next population (used to resume)
    np.savez_compressed(path, gen=gen, W_eval=W_eval, W=W_next, fit=fit, **chef.state())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", type=int, default=1500)
    ap.add_argument("--towers", type=int, default=C.GEN_TOWERS)
    ap.add_argument("--days", type=int, default=C.GEN_DAYS)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="runs/phaseA")
    ap.add_argument("--ckpt-every", type=int, default=25)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-chef", action="store_true")
    args = ap.parse_args()

    n_threads = setup_threads()
    os.makedirs(args.out, exist_ok=True)
    chef = Chef(args.seed, enabled=not args.no_chef)
    start = 0
    W = init_pool(np.random.default_rng(args.seed))
    metrics_path = os.path.join(args.out, "metrics.csv")

    if args.resume:
        ck = sorted(glob.glob(os.path.join(args.out, "ckpt_gen*.npz")))
        if ck:
            d = np.load(ck[-1])
            W = d["W"]
            chef.load(d)
            start = int(d["gen"]) + 1
            print(f"Resuming from {ck[-1]} (generation {start})")
            # drop metric rows after the checkpoint
            if os.path.exists(metrics_path):
                with open(metrics_path, encoding="utf-8") as fh:
                    rows = [r for r in csv.DictReader(fh) if int(r["gen"]) < start]
                if rows:
                    with open(metrics_path, "w", newline="", encoding="utf-8") as fh:
                        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                        w.writeheader()
                        w.writerows(rows)
    elif os.path.exists(metrics_path):
        os.remove(metrics_path)

    print(f"Threads: {n_threads} | {args.towers} towers x {args.days} days / generation | "
          f"chef: {'ON' if chef.enabled else 'OFF'} | output: {args.out}")
    prm = C.param_array()
    t_start = time.perf_counter()
    fh = None
    writer = None
    for gen in range(start, args.gens):
        rng = np.random.default_rng([args.seed, gen])
        quality = chef.step(rng) if chef.enabled else 0.0
        prm[7] = chef.overeat_eff()
        out = simulate(prm, W, np.zeros(W.shape[0], dtype=np.int64),
                       make_seeds([args.seed, gen], args.towers), args.days)
        fit = fitness(out)
        row = dict(gen=gen, chef_quality=quality, overeat_eff=prm[7],
                   fit_mean=fit.mean(), fit_best=fit.max(), **metrics(out, args.days, args.towers))
        if writer is None:
            new = not os.path.exists(metrics_path)
            fh = open(metrics_path, "a", newline="", encoding="utf-8")
            writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
            if new:
                writer.writeheader()
        writer.writerow(row)

        last = gen == args.gens - 1
        W_next = W if last else next_gen(W, fit, rng)
        if gen % args.ckpt_every == 0 or last:
            fh.flush()
            save_ckpt(os.path.join(args.out, f"ckpt_gen{gen:05d}.npz"), gen, W, W_next, fit, chef)
        if gen % 10 == 0 or last:
            el = time.perf_counter() - t_start
            done = gen - start + 1
            eta = el / done * (args.gens - gen - 1)
            print(f"gen {gen:5d} | mean lifetime {row['fit_mean']:6.1f} days | deaths/tower/year {row['deaths_per_tower_year']:7.0f} | "
                  f"hungry% top/mid/bottom {row['hungry_pct_top']:4.1f}/{row['hungry_pct_mid']:4.1f}/{row['hungry_pct_bottom']:4.1f} | "
                  f"plates/day top {row['plates_taken_per_day_top']:.2f} | wasted {row['waste_pct']:4.1f}% | "
                  f"chef {quality:.2f} | ~{eta / 60:.0f} min left")
        W = W_next
    if fh:
        fh.close()
    plot_run(args.out)
    print(f"\nDone in {(time.perf_counter() - t_start) / 60:.1f} min. Charts: {args.out}/charts_*.png")


if __name__ == "__main__":
    main()
