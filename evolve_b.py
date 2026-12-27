"""Step 3 - phase B (Act 4 of the video): change the tower, not the AIs.

Every branch continues from the SAME phase A checkpoint (the same evolved brains) and changes exactly one thing:

  control  : nothing changes (baseline).
  talk     : AIs can "speak": one of 4 signals a day, heard one floor up and one floor down.
             A signal does nothing by itself; any meaning has to evolve.
  rule     : on the last night of each month, before the reshuffle, everyone votes on a limit per AI per day:
             1 / 2 / 3 plates / no limit. The median vote is binding for the next month. Starts with no limit.
  imposed  : comparison for "rule": a 1-plate limit imposed from the first day, without a vote.
  sharers  : 20% of the pool become sharing AIs (always take exactly 1 plate, never grab, steal or drain).
             They reproduce under the same selection as everyone else.

  python evolve_b.py --mode rule --seed 1
  python evolve_b.py --mode talk --seed 2 --gens 800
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
from sandbox10.engine import simulate, N_VOTE, N_SIG, T_RULE_BLOCKED
from sandbox10.evo import fitness, next_gen_typed, metrics, expand_to_arch_b
from sandbox10.plots import plot_run

MODES = ("control", "talk", "rule", "sharers", "imposed")


def mutual_info(counts):
    """Mutual information (bits) between the signal and the state of the sender (hungry / fed / overfed)."""
    p = counts / max(counts.sum(), 1.0)
    ps = p.sum(axis=1, keepdims=True)
    pt = p.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = p * np.log2(p / (ps * pt))
    return float(np.nansum(t))


def latest_ckpt(folder):
    files = sorted(glob.glob(os.path.join(folder, "ckpt_gen*.npz")))
    return files[-1] if files else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=MODES, required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--gens", type=int, default=800)
    ap.add_argument("--towers", type=int, default=C.GEN_TOWERS)
    ap.add_argument("--days", type=int, default=C.GEN_DAYS)
    ap.add_argument("--from-run", default="runs/phaseA")
    ap.add_argument("--out", default=None)
    ap.add_argument("--sharers-frac", type=float, default=0.2)
    ap.add_argument("--ckpt-every", type=int, default=25)
    args = ap.parse_args()
    out_dir = args.out or os.path.join("runs", "phaseB", f"{args.mode}_s{args.seed}")
    os.makedirs(out_dir, exist_ok=True)
    n_threads = setup_threads()
    metrics_path = os.path.join(out_dir, "metrics.csv")

    chef = Chef(0)
    ck = latest_ckpt(out_dir)
    if ck:
        d = np.load(ck)
        if int(d["gen"]) >= args.gens - 1:
            print(f"{out_dir}: already done ({ck}), skipping.")
            return
        W, gtype = d["W"], d["gtype"]
        chef.load(d)
        start = int(d["gen"]) + 1
        print(f"Resuming {out_dir} at generation {start}")
        if os.path.exists(metrics_path):
            with open(metrics_path, encoding="utf-8") as fh:
                rows = [r for r in csv.DictReader(fh) if int(r["gen"]) < start]
            with open(metrics_path, "w", newline="", encoding="utf-8") as fh:
                if rows:
                    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                    w.writeheader()
                    w.writerows(rows)
    else:
        src = latest_ckpt(args.from_run)
        if src is None:
            raise SystemExit(f"No phase A checkpoint in {args.from_run}. Run evolve.py first.")
        d = np.load(src)
        rng0 = np.random.default_rng([777, args.seed])
        W = expand_to_arch_b(d["W"], rng0)
        chef.load(d)
        gtype = np.zeros(W.shape[0], dtype=np.int64)
        if args.mode == "sharers":
            n = int(round(args.sharers_frac * W.shape[0]))
            gtype[rng0.choice(W.shape[0], size=n, replace=False)] = C.POLICY_FAIR
        start = 0
        if os.path.exists(metrics_path):
            os.remove(metrics_path)
        print(f"Starting {out_dir} from {src} (phase A generation {int(d['gen'])})")

    prm = C.param_array(talk=args.mode == "talk", rule=args.mode in ("rule", "imposed"), imposed=args.mode == "imposed")
    print(f"Threads: {n_threads} | mode: {args.mode} | seed {args.seed} | {args.gens} generations")
    t0 = time.perf_counter()
    fh = writer = None
    for gen in range(start, args.gens):
        rng = np.random.default_rng([args.seed, 1000 + gen, MODES.index(args.mode)])
        quality = chef.step(rng) if chef.enabled else 0.0
        prm[7] = chef.overeat_eff()
        out = simulate(prm, W, gtype, make_seeds([args.seed, 5000 + gen, MODES.index(args.mode)], args.towers), args.days)
        fit = fitness(out)
        row = dict(gen=gen, chef_quality=quality, overeat_eff=prm[7], fit_mean=fit.mean(), fit_best=fit.max(),
                   **metrics(out, args.days, args.towers))
        ad = out["agentdays_f"].sum()
        if args.mode == "imposed":
            row["rule_blocked_per_day"] = out["totals"][:, T_RULE_BLOCKED].sum() / ad
        if args.mode == "rule":
            caps = out["caps_month"][:, 1:]
            caps = caps[caps >= 0]
            for k, name in enumerate(("cap1", "cap2", "cap3", "nolimit")):
                row[f"rule_share_{name}"] = 100.0 * (caps == k).mean() if caps.size else 0.0
            vh = out["vote_hist"].sum(axis=0)
            for k, name in enumerate(("cap1", "cap2", "cap3", "nolimit")):
                row[f"vote_share_{name}"] = 100.0 * vh[k] / max(vh.sum(), 1)
            row["rule_blocked_per_day"] = out["totals"][:, T_RULE_BLOCKED].sum() / ad
        if args.mode == "talk":
            ss = out["sig_state"].sum(axis=0)
            row["signal_info_bits"] = mutual_info(ss)
            ps = ss.sum(axis=1) / max(ss.sum(), 1)
            row["signal_entropy_bits"] = float(-(ps[ps > 0] * np.log2(ps[ps > 0])).sum())
            for k in range(N_SIG):
                row[f"signal_{k}_share"] = 100.0 * ps[k]
        if args.mode == "sharers":
            fair = gtype == C.POLICY_FAIR
            row["sharers_pool_pct"] = 100.0 * fair.mean()
            row["sharers_lifetime"] = fit[fair].mean() if fair.any() else 0.0
            row["others_lifetime"] = fit[~fair].mean() if (~fair).any() else 0.0
        if writer is None:
            new = not os.path.exists(metrics_path) or os.path.getsize(metrics_path) == 0
            fh = open(metrics_path, "a", newline="", encoding="utf-8")
            writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
            if new:
                writer.writeheader()
        writer.writerow(row)

        last = gen == args.gens - 1
        if last:
            Wn, Tn = W, gtype
        else:
            Wn, Tn = next_gen_typed(W, gtype, fit, rng)
        if gen % args.ckpt_every == 0 or last:
            fh.flush()
            np.savez_compressed(os.path.join(out_dir, f"ckpt_gen{gen:05d}.npz"), gen=gen, W_eval=W, gtype_eval=gtype,
                                W=Wn, gtype=Tn, fit=fit, mode=args.mode, **chef.state())
        if gen % 10 == 0 or last:
            el = time.perf_counter() - t0
            eta = el / (gen - start + 1) * (args.gens - gen - 1)
            extra = ""
            if args.mode == "rule":
                extra = f" | 1-plate law {row['rule_share_cap1']:4.0f}% / no limit {row['rule_share_nolimit']:4.0f}%"
            elif args.mode == "talk":
                extra = f" | information in signals {row['signal_info_bits']:.3f} bits"
            elif args.mode == "sharers":
                extra = f" | sharing AIs {row['sharers_pool_pct']:4.1f}% of pool"
            print(f"gen {gen:4d} | lifetime {row['fit_mean']:6.1f} | hungry% bottom {row['hungry_pct_bottom']:5.1f} | "
                  f"plates to floor 66 {row['plates_reaching_bottom']:5.2f}{extra} | ~{eta / 60:.0f} min left")
        W, gtype = Wn, Tn
    if fh:
        fh.close()
    plot_run(out_dir)
    print(f"Done {out_dir} in {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
