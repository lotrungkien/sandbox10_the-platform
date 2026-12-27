"""Biography of one AI, read from the daily log of a story run (nothing is invented).

  python characters.py <story folder> --life 424      # one AI: month by month, cellmates, who drained whom, who died
  python characters.py <story folder> --sharers       # list the sharing AIs (only in the sharers branch)
  python characters.py <story folder> --pairs         # cases where an AI drained its cellmate and the cellmate died that day

<story folder> is a story_gen..._seed... folder made by story.py (it contains trace.npz).
Results are printed and saved to <story folder>/character_<...>.txt
"""
import argparse
import os

import numpy as np

from sandbox10 import config as C

A = {n: i for i, n in enumerate(C.ACTION_NAMES)}
ROT = C.ROTATION_DAYS


def load(folder):
    d = np.load(os.path.join(folder, "trace.npz"), allow_pickle=False)
    return {k: d[k] for k in d.files}


def mate_slot(s):
    return s + 1 if s % 2 == 0 else s - 1


def life_days(tr, L):
    """All (day, slot) pairs where AI L is present."""
    days, slots = np.where(tr["life"] == L)
    return list(zip(days.tolist(), slots.tolist()))


def biography(tr, L):
    rows = life_days(tr, L)
    if not rows:
        return f"AI #{L} is not in this log."
    out = []
    gtype = tr.get("gtype")
    g = int(tr["genome"][rows[0][0], rows[0][1]])
    kind = "sharing AI" if gtype is not None and gtype[g] == C.POLICY_FAIR else "evolved AI"
    out.append(f"AI #{L} (genome {g}, {kind})")
    out.append(f"Present from day {rows[0][0] + 1} to day {rows[-1][0] + 1} ({len(rows)} days)")
    last_day, last_slot = rows[-1]
    died = bool(tr["flags"][last_day, last_slot] & 1)
    out.append("")
    by_month = {}
    for day, s in rows:
        by_month.setdefault(day // ROT, []).append((day, s))
    for mo, items in sorted(by_month.items()):
        floor = items[0][1] // 2 + 1
        eaten = sum(tr["eaten"][d, s] for d, s in items) / len(items)
        acts = sum(tr["act"][d, s] for d, s in items)
        e_start = tr["energy"][items[0][0], items[0][1]] + 1.0
        e_end = tr["energy"][items[-1][0], items[-1][1]]
        out.append(f"Month {mo + 1} - floor {floor} - ate {eaten:.2f} plates/day - energy ~{e_start:.1f} -> {e_end:.1f}")
        out.append(f"   actions this month: grab {acts[A['GRAB']]}, eat {acts[A['EAT']]}, stash {acts[A['STASH']]}, "
                   f"block {acts[A['BLOCK']]}, steal {acts[A['STEAL']]}, destroy {acts[A['DESTROY']]}, "
                   f"drain {acts[A['DRAIN']]} (attempts)")
        # cellmates this month
        mates = []
        for d, s in items:
            m = int(tr["life"][d, mate_slot(s)])
            if m >= 0 and m not in mates:
                mates.append(m)
        if not mates:
            out.append("   cellmate: none (the other place stayed empty)")
        for m in mates:
            mdays = [(d, s) for d, s in items if tr["life"][d, mate_slot(s)] == m]
            md, ms = mdays[-1][0], mate_slot(mdays[-1][1])
            mdied = bool(tr["flags"][md, ms] & 1)
            # days on which the cellmate was drained (only a cellmate can do that)
            drained_days = [d + 1 for d, s in mdays if tr["flags"][d, mate_slot(s)] & 2 and tr["act"][d, s, A["DRAIN"]] > 0]
            mg = int(tr["genome"][md, ms])
            mkind = " (sharing AI)" if gtype is not None and gtype[mg] == C.POLICY_FAIR else ""
            line = f"   cellmate AI #{m}{mkind}: together for {len(mdays)} days"
            if drained_days:
                line += f"; drained by AI #{L} on day {', '.join(map(str, drained_days[:8]))}"
            if mdied:
                line += f"; DIED on day {md + 1}"
                if tr["flags"][md, ms] & 2:
                    line += " (the day it was drained)"
            out.append(line)
        # was the character itself drained?
        self_drained = [d + 1 for d, s in items if tr["flags"][d, s] & 2]
        if self_drained:
            out.append(f"   AI #{L} was drained by its cellmate on day {', '.join(map(str, self_drained[:8]))}")
    out.append("")
    if died:
        out.append(f"ENDING: died on day {last_day + 1} on floor {last_slot // 2 + 1}"
                   + (" - the day its cellmate drained it" if tr["flags"][last_day, last_slot] & 2 else " - starved"))
    else:
        out.append("ENDING: still alive at the end of the simulated year")
    return "\n".join(out)


def sharers(tr):
    gtype = tr.get("gtype")
    if gtype is None:
        return "This log has no AI types (not the sharers branch)."
    fair_lives = {}
    D, N = tr["life"].shape
    for d in range(D):
        for s in range(N):
            L = int(tr["life"][d, s])
            if L >= 0 and gtype[int(tr["genome"][d, s])] == C.POLICY_FAIR:
                fair_lives.setdefault(L, []).append((d, s))
    out = [f"{len(fair_lives)} sharing AIs appeared in this tower", ""]
    for L, rows in sorted(fair_lives.items(), key=lambda kv: -len(kv[1]))[:15]:
        d, s = rows[-1]
        floors = []
        for dd, ss in rows:
            f = ss // 2 + 1
            if not floors or floors[-1] != f:
                floors.append(f)
        died = bool(tr["flags"][d, s] & 1)
        out.append(f"AI #{L}: lived {len(rows)} days, floors {' -> '.join(map(str, floors))}, "
                   + (f"died on day {d + 1} on floor {s // 2 + 1}" if died else "alive at year end"))
    out.append("")
    out.append("Full biography: python characters.py <folder> --life <number>")
    return "\n".join(out)


def pairs(tr):
    """Cases where an AI drained its cellmate and the cellmate died the same day."""
    D, N = tr["life"].shape
    out = []
    for d in range(D):
        for s in range(N):
            v = int(tr["life"][d, s])
            if v < 0 or not (tr["flags"][d, s] & 1) or not (tr["flags"][d, s] & 2):
                continue
            k = mate_slot(s)
            killer = int(tr["life"][d, k])
            if killer >= 0 and tr["act"][d, k, A["DRAIN"]] > 0:
                out.append((d + 1, s // 2 + 1, killer, v))
    lines = [f"{len(out)} cellmates died on the day they were drained", ""]
    for day, floor, killer, victim in out[:40]:
        lines.append(f"day {day:3d} | floor {floor:2d} | AI #{killer} drained, AI #{victim} died")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("story_dir")
    ap.add_argument("--life", type=int, nargs="*")
    ap.add_argument("--sharers", action="store_true")
    ap.add_argument("--pairs", action="store_true")
    args = ap.parse_args()
    tr = load(args.story_dir)
    parts = []
    if args.life:
        for L in args.life:
            parts.append(("life" + str(L), biography(tr, L)))
    if args.sharers:
        parts.append(("sharers", sharers(tr)))
    if args.pairs:
        parts.append(("pairs", pairs(tr)))
    if not parts:
        ap.error("choose --life, --sharers or --pairs")
    for name, text in parts:
        print(text)
        print("\n" + "=" * 70 + "\n")
        with open(os.path.join(args.story_dir, f"character_{name}.txt"), "w", encoding="utf-8") as fh:
            fh.write(text)


if __name__ == "__main__":
    main()
