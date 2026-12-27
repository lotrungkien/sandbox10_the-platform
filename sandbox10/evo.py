"""Evolution of the prisoner population, and the per-generation metrics."""
import numpy as np

from . import config as C
from .engine import (T_KITCHEN, T_OVEREAT_LOSS, T_CAP_LOSS, T_SPILLED, T_SPOILED, T_DESTROYED,
                     T_STASH_LOST, T_DRAINS, T_STOLEN)


def init_pool(rng, G=C.POOL):
    return rng.normal(0.0, C.INIT_SIGMA, size=(G, C.N_PARAMS))


def fitness(out):
    """Expected lifetime of each genome = total days lived / (deaths + 1).

    This handles lives cut short by the end of the episode (still alive) correctly:
    they add days lived but no death.
    """
    days = out["g_days"].sum(axis=0)
    deaths = out["g_deaths"].sum(axis=0)
    return (days + 1.0) / (deaths + 1.0)


def next_gen(W, fit, rng):
    G = W.shape[0]
    order = np.argsort(-fit)
    n_elite = int(C.ELITE_FRAC * G)
    newW = np.empty_like(W)
    newW[:n_elite] = W[order[:n_elite]]
    half = order[: G // 2]
    for i in range(n_elite, G):
        cand = rng.choice(half, size=C.TOURNAMENT, replace=False)
        parent = cand[np.argmax(fit[cand])]
        child = W[parent].copy()
        mask = rng.random(W.shape[1]) < C.MUT_PROB
        child[mask] += rng.normal(0.0, C.MUT_SIGMA, size=mask.sum())
        newW[i] = child
    return newW


def next_gen_typed(W, gtype, fit, rng):
    """Like next_gen, but children also inherit the policy type of their parent.

    A hand-written AI (e.g. FAIR) has FAIR children; mutation only changes the weights of neural-network AIs.
    So if the sharing AIs live longer they spread through the pool; if not, they are selected away.
    """
    G = W.shape[0]
    order = np.argsort(-fit)
    n_elite = int(C.ELITE_FRAC * G)
    newW = np.empty_like(W)
    newT = np.empty_like(gtype)
    newW[:n_elite] = W[order[:n_elite]]
    newT[:n_elite] = gtype[order[:n_elite]]
    half = order[: G // 2]
    for i in range(n_elite, G):
        cand = rng.choice(half, size=C.TOURNAMENT, replace=False)
        parent = cand[np.argmax(fit[cand])]
        child = W[parent].copy()
        if gtype[parent] == C.POLICY_NN:
            mask = rng.random(W.shape[1]) < C.MUT_PROB
            child[mask] += rng.normal(0.0, C.MUT_SIGMA, size=mask.sum())
        newW[i] = child
        newT[i] = gtype[parent]
    return newW, newT


def expand_to_arch_b(WA, rng):
    """Convert phase A genomes (14-16-16-9) to layout B (23-16-16-17) WITHOUT changing their behaviour.

    - Weights from the 9 new inputs = 0: at first the AIs "hear" nothing and do not know the law.
    - Signal outputs: random (signals mean nothing at first).
    - Vote outputs: strongly biased to "no limit", so the starting point is a tower without a law;
        a law can only appear if evolution finds it.
    """
    iA, h1, h2, oA = C.ARCH_A
    iB, _, _, oB = C.ARCH_B
    G = WA.shape[0]
    WB = np.zeros((G, C.n_params(C.ARCH_B)))
    pA = pB = 0
    w1 = WA[:, pA:pA + iA * h1].reshape(G, iA, h1)
    pA += iA * h1
    nw1 = np.zeros((G, iB, h1))
    nw1[:, :iA] = w1
    WB[:, pB:pB + iB * h1] = nw1.reshape(G, -1)
    pB += iB * h1
    n = h1 + h1 * h2 + h2                               # b1, W2, b2 unchanged
    WB[:, pB:pB + n] = WA[:, pA:pA + n]
    pA += n
    pB += n
    w3 = WA[:, pA:pA + h2 * oA].reshape(G, h2, oA)
    pA += h2 * oA
    nw3 = np.empty((G, h2, oB))
    nw3[:, :, :oA] = w3
    nw3[:, :, oA:oA + 4] = rng.normal(0.0, C.INIT_SIGMA, size=(G, h2, 4))   # signals
    nw3[:, :, oA + 4:] = rng.normal(0.0, 0.3, size=(G, h2, 4))             # votes
    WB[:, pB:pB + h2 * oB] = nw3.reshape(G, -1)
    pB += h2 * oB
    b3 = np.empty((G, oB))
    b3[:, :oA] = WA[:, pA:pA + oA]
    b3[:, oA:oA + 4] = rng.normal(0.0, C.INIT_SIGMA, size=(G, 4))
    b3[:, oA + 4:] = np.array([0.0, 0.0, 0.0, 3.0])                         # default: no limit
    WB[:, pB:pB + oB] = b3
    return WB


BANDS = (("top", 0, C.FLOORS // 3), ("mid", C.FLOORS // 3, 2 * C.FLOORS // 3), ("bottom", 2 * C.FLOORS // 3, C.FLOORS))


def metrics(out, days, n_towers):
    d = {}
    ad = out["agentdays_f"].sum(axis=0)
    hungry = out["hungry_f"].sum(axis=0)
    deaths = out["deaths_f"].sum(axis=0)
    taken = out["taken_f"].sum(axis=0)
    acts = out["act_plat"].sum(axis=0) + out["act_cell"].sum(axis=0)
    T = out["totals"].sum(axis=0)
    d["deaths_per_tower_year"] = deaths.sum() / n_towers * 360.0 / days
    waste = T[T_OVEREAT_LOSS] + T[T_CAP_LOSS] + T[T_SPILLED] + T[T_SPOILED] + T[T_DESTROYED] + T[T_STASH_LOST]
    d["waste_pct"] = 100.0 * waste / T[T_KITCHEN]
    # waste by type (% of all food cooked)
    k = 100.0 / T[T_KITCHEN]
    d["waste_overeat_pct"] = k * T[T_OVEREAT_LOSS]          # overeating the body could not keep
    d["waste_cap_pct"] = k * T[T_CAP_LOSS]                  # eating when already full
    d["waste_spill_pct"] = k * T[T_SPILLED]                 # spilled while grabbing
    d["waste_destroy_pct"] = k * T[T_DESTROYED]             # destroyed on purpose
    d["waste_spoil_pct"] = k * (T[T_SPOILED] + T[T_STASH_LOST])  # hidden food that spoiled or was lost at death
    d["drains_per_tower_year"] = T[T_DRAINS] / n_towers * 360.0 / days
    d["drain_deaths_per_tower_year"] = out["drain_deaths_f"].sum() / n_towers * 360.0 / days
    d["steals_per_tower_year"] = T[T_STOLEN] / n_towers * 360.0 / days
    for name, lo, hi in BANDS:
        a = ad[lo:hi].sum()
        d[f"hungry_pct_{name}"] = 100.0 * hungry[lo:hi].sum() / a
        d[f"deaths_share_{name}"] = 100.0 * deaths[lo:hi].sum() / max(deaths.sum(), 1)
        d[f"plates_taken_per_day_{name}"] = taken[lo:hi].sum() / a
        for q, an in enumerate(C.ACTION_NAMES):
            d[f"{name}_{an}"] = acts[lo:hi, q].sum() / a
    d["plates_reaching_bottom"] = out["arrive_f"][:, -1].sum() / (n_towers * days)
    return d
