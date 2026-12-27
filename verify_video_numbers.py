"""Check the numbers said or shown in the video against the files in results/.

  python verify_video_numbers.py

No simulation is run except the two hand-written towers of the first check (a few seconds).
"""
import csv
import os
import re

import numpy as np

from sandbox10 import config as C
from sandbox10.common import make_seeds, setup_threads
from sandbox10.engine import simulate

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
failed = 0


def load(name):
    with open(os.path.join(HERE, name), encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def check(claim, found, ok):
    global failed
    failed += not ok
    print(f"[{'OK' if ok else 'FAIL'}] {claim}\n       {found}")


def fair_tower():
    setup_threads()
    G = C.POOL
    gtype = np.full(G, C.POLICY_FAIR, dtype=np.int64)
    out = simulate(C.param_array(), np.zeros((G, C.N_PARAMS)), gtype, make_seeds(1, 2), C.GEN_DAYS)
    return out["arrive_f"].sum(axis=0) / (2 * C.GEN_DAYS), out["deaths_f"].sum()


arrive, deaths = fair_tower()
check("If every AI takes exactly one plate, everyone lives and floor 66 gets its two plates",
      f"plates at floor 1 / 33 / 66: {arrive[0]:.0f} / {arrive[32]:.0f} / {arrive[65]:.0f}, deaths: {deaths:.0f}",
      arrive[65] == 2 and arrive[32] == 68 and deaths == 0)

with open(os.path.join(HERE, "validate_summary.csv"), encoding="utf-8") as fh:
    v = {r["scenario"]: r for r in csv.DictReader(fh)}["fair95_greedy5"]
check("One AI in twenty grabs more: floor 33 gets 14 plates where it needed 68",
      f"plates at floor 33: {float(v['plates_at_floor33']):.1f}, at floor 66: {float(v['plates_at_floor66']):.1f}",
      round(float(v["plates_at_floor33"])) == 14)

a = load("phaseA_metrics.csv")
check("Food destroyed on purpose fell from 21% to 0%",
      f"generation 0: {a['waste_destroy_pct'][0]:.1f}%, last 50 generations: {a['waste_destroy_pct'][-50:].mean():.2f}%",
      round(a["waste_destroy_pct"][0]) == 21 and a["waste_destroy_pct"][-50:].mean() < 0.05)
check("Total food wasted: 68% at the start, 73% at the end",
      f"{a['waste_pct'][0]:.1f}% -> {a['waste_pct'][-50:].mean():.1f}%",
      round(a["waste_pct"][0]) == 68 and round(a["waste_pct"][-50:].mean()) == 73)
d, k = a["deaths_per_tower_year"][-50:].mean(), a["drain_deaths_per_tower_year"][-50:].mean()
check("About half of all deaths came on a day the AI was drained (690 of 1,356)", f"{k:.0f} of {d:.0f} per tower per year ({100 * k / d:.0f}%)",
      abs(k - 690) < 2 and abs(d - 1356) < 2)
check("Floor 66 gets nothing after evolution", f"plates per day, last 50 generations: {a['plates_reaching_bottom'][-50:].mean():.3f}",
      a["plates_reaching_bottom"][-50:].max() == 0)

for seed, law, claim in ((2, "cap2", "Vote, run 1: two plates; life expectancy about 33 days"),
                         (3, "cap1", "Vote, run 2: one plate; about 31 days")):
    r = load(f"rule_s{seed}_metrics.csv")
    life, share = np.median(r["fit_mean"][400:]), 100 * (r[f"rule_share_{law}"][400:] > 50).mean()
    check(claim, f"seed {seed}, generations 400-799: median lifetime {life:.1f} days; that law held most months in {share:.0f}% of generations",
          round(life) == (33 if seed == 2 else 31))
r = load("rule_s1_metrics.csv")
check("Vote, run 3: three plates, later voted away; back to about 21-22 days",
      f"seed 1: 3-plate law in {r['rule_share_cap3'][100:600].mean():.0f}% of months in generations 100-599, "
      f"{r['rule_share_cap3'][-50:].mean():.0f}% in the last 50; final lifetime {r['fit_mean'][-50:].mean():.1f} days",
      r["rule_share_cap3"][100:600].mean() > 90 and r["rule_share_cap3"][-50:].mean() < 1)

s = open(os.path.join(HERE, "compare_summary.txt"), encoding="utf-8").read()
z = [float(x) for x in re.findall(r"plates reaching floor 66\s+([\d.]+)", s)]
check("Floor 66 gets nothing in every version of the tower", f"plates per day in the {len(z)} phase B branches: {z}", len(z) == 5 and max(z) == 0)
q = re.search(r"sharing AIs in the pool %\s+([\d.]+)", s)
check("By the end, not one kind AI was left", f"sharing AIs in the pool: {q[1]}%", float(q[1]) == 0)
years = 2 * 1500 * C.GEN_TOWERS + 11 * 800 * C.GEN_TOWERS
check("More than 700,000 simulated years", f"(2 x 1500 + 11 x 800) generations x {C.GEN_TOWERS} towers x 1 year = {years:,}", years > 700000)
print(f"\n{'ALL OK' if not failed else str(failed) + ' CHECK(S) FAILED'}")
raise SystemExit(1 if failed else 0)
