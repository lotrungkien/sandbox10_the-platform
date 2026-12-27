"""Step 4 - story run: ONE tower with a full daily log, using the brains of a checkpoint.
This is how the characters in the video were found.

  python story.py runs/phaseA                  # newest checkpoint
  python story.py runs/phaseA --gen 300        # checkpoint closest to generation 300
  python story.py runs/phaseA --seed 7         # another tower

Output (in <run>/story_gen<g>_seed<s>/):
  trace.npz              raw daily log
  lives_months.csv       one row = one AI in one month: floor, plates, actions
  same_ai_candidates.txt AIs that lived in different parts of the tower, sorted by how much their behaviour changed
"""
import argparse
import csv
import glob
import os
import re

import numpy as np

from sandbox10 import config as C
from sandbox10.chef import Chef
from sandbox10.common import setup_threads
from sandbox10.engine import simulate

AGGR = ("BLOCK", "STEAL", "DRAIN", "DESTROY")


def band_of(floor0):
    if floor0 < C.FLOORS // 3:
        return "top"
    if floor0 < 2 * C.FLOORS // 3:
        return "mid"
    return "bottom"


def pick_ckpt(run, gen):
    files = sorted(glob.glob(os.path.join(run, "ckpt_gen*.npz")))
    if not files:
        raise SystemExit(f"No checkpoint found in {run}")
    if gen is None:
        return files[-1]
    gens = [int(re.search(r"gen(\d+)", f).group(1)) for f in files]
    return files[int(np.argmin([abs(x - gen) for x in gens]))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--gen", type=int, default=None)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--days", type=int, default=C.GEN_DAYS)
    args = ap.parse_args()

    setup_threads()
    path = pick_ckpt(args.run, args.gen)
    d = np.load(path)
    gen = int(d["gen"])
    W = d["W_eval"]
    gtype = d["gtype_eval"] if "gtype_eval" in d.files else np.zeros(W.shape[0], dtype=np.int64)
    mode = str(d["mode"]) if "mode" in d.files else "phaseA"
    chef = Chef(0)
    chef.load(d)
    prm = C.param_array(talk=mode == "talk", rule=mode in ("rule", "imposed"), imposed=mode == "imposed")
    prm[7] = chef.overeat_eff()
    out = simulate(prm, W, gtype, np.array([np.uint64(1000003 * args.seed + 17)]), args.days, trace=True)
    tr = out["trace"]
    od = os.path.join(args.run, f"story_gen{gen:05d}_seed{args.seed}")
    os.makedirs(od, exist_ok=True)
    np.savez_compressed(os.path.join(od, "trace.npz"), **tr, overeat_eff=prm[7], gen=gen, seed=args.seed,
                        mode=mode, gtype=gtype, caps_month=out["caps_month"][0])

    # ---- group by (AI, month) ----
    recs = {}
    D, N = tr["life"].shape
    for day in range(D):
        mo = day // C.ROTATION_DAYS
        for s in range(N):
            L = int(tr["life"][day, s])
            key = (L, mo)
            r = recs.get(key)
            if r is None:
                if L < 0:
                    continue
                r = recs[key] = dict(life=L, genome=int(tr["genome"][day, s]), month=mo + 1, floor=s // 2 + 1,
                                     days=0, eaten=0.0, died=0, energy_end=0.0,
                                     acts=np.zeros(C.N_ACT, dtype=np.int64))
            r["days"] += 1
            r["eaten"] += tr["eaten"][day, s]
            r["acts"] += tr["act"][day, s]
            r["energy_end"] = float(tr["energy"][day, s])
            r["died"] |= int(tr["flags"][day, s] & 1)

    with open(os.path.join(od, "lives_months.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["life", "genome", "month", "floor", "days", "plates_per_day", "energy_end", "died"]
                   + [f"{a}_per_day" for a in C.ACTION_NAMES])
        for r in sorted(recs.values(), key=lambda r: (r["life"], r["month"])):
            w.writerow([r["life"], r["genome"], r["month"], r["floor"], r["days"],
                        round(r["eaten"] / r["days"], 3), round(r["energy_end"], 2), r["died"]]
                       + [round(x / r["days"], 3) for x in r["acts"]])

    # ---- find "same AI, different floors" characters ----
    by_life = {}
    for r in recs.values():
        if r["days"] >= 10:
            by_life.setdefault(r["life"], []).append(r)
    idx = {a: i for i, a in enumerate(C.ACTION_NAMES)}
    cands = []
    for L, ms in by_life.items():
        bands = {band_of(m["floor"] - 1) for m in ms}
        if len(bands) < 2:
            continue
        top = [m for m in ms if band_of(m["floor"] - 1) == "top"]
        bot = [m for m in ms if band_of(m["floor"] - 1) == "bottom"]
        over = max([m["eaten"] / m["days"] for m in top], default=1.0) - 1.0
        aggr = max([sum(m["acts"][idx[a]] for a in AGGR) / m["days"] for m in bot], default=0.0)
        score = len(bands) + over + aggr
        cands.append((score, L, sorted(ms, key=lambda m: m["month"])))
    cands.sort(key=lambda c: -c[0])

    lines = [f"Checkpoint: {path} (generation {gen}, mode {mode}) | tower seed {args.seed} | overeating efficiency {prm[7]:.2f}"]
    if mode == "rule":
        names = ["1 plate", "2 plates", "3 plates", "no limit"]
        caps = [names[c] for c in out["caps_month"][0] if c >= 0]
        lines.append("Law in each month: " + " | ".join(f"M{i + 1}: {c}" for i, c in enumerate(caps)))
    lines.append("")
    for score, L, ms in cands[:10]:
        lines.append(f"AI #{L} (genome {ms[0]['genome']}) - contrast score {score:.2f}")
        for m in ms:
            a = m["acts"] / m["days"]
            kind = " [sharing AI]" if gtype[m["genome"]] == C.POLICY_FAIR else ""
            lines.append(f"  {kind} month {m['month']:2d} | floor {m['floor']:2d} ({band_of(m['floor'] - 1):6s}) | "
                         f"{m['eaten'] / m['days']:.2f} plates/day | grab {a[idx['GRAB']]:.2f} stash {a[idx['STASH']]:.2f} "
                         f"block {a[idx['BLOCK']]:.2f} steal {a[idx['STEAL']]:.2f} drain {a[idx['DRAIN']]:.2f} "
                         f"destroy {a[idx['DESTROY']]:.2f} | energy at end {m['energy_end']:.1f}"
                         f"{' | DIED' if m['died'] else ''}")
        lines.append("")
    if not cands:
        lines.append("No AI lived in two parts of the tower (>= 10 days each) in this run. Try another seed.")
    text = "\n".join(lines)
    with open(os.path.join(od, "same_ai_candidates.txt"), "w", encoding="utf-8") as fh:
        fh.write(text)

    deaths = out["deaths_f"][0]
    print(text[:4000])
    print(f"Deaths this year: top {deaths[:22].sum():.0f} | middle {deaths[22:44].sum():.0f} | bottom {deaths[44:].sum():.0f}"
          f" | mean plates reaching floor 66 {tr['food'][:, -1].mean():.2f}/day")
    print(f"Saved: {od}")


if __name__ == "__main__":
    main()
