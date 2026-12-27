"""Tower simulation core, written in Numba.

Each tower runs one full episode in one thread; many towers run in parallel with prange.
Every tower has its own RNG (splitmix64), so on the same machine the same seed gives the same result.

The brain layout is passed in as `arch` = [n_in, h1, h2, n_out]:
    - Phase A: [14, 16, 16, 9]   (action outputs only)
    - Phase B: [23, 16, 16, 17]  (+8 inputs to hear the floors above/below, +1 input for the current law,
                                                                     +4 signal outputs, +4 vote outputs)
Genomes converted from phase A behave exactly as before.
"""
import numpy as np
from numba import njit, prange

# Actions
A_WAIT, A_EAT, A_GRAB, A_STASH, A_BLOCK, A_STEAL, A_DESTROY, A_EAT_STASH, A_DRAIN = 0, 1, 2, 3, 4, 5, 6, 7, 8
N_ACTIONS = 9
N_SIG = 4          # number of discrete signals
N_VOTE = 4         # laws to vote for: at most 1 / 2 / 3 plates a day / no limit
BASE_IN = 14
# Policy types
P_NN, P_FAIR, P_GREEDY, P_HOARDER = 0, 1, 2, 3

SMAX = 8           # maximum size of the hidden-food array (STASH_CAP must be <= SMAX)
MAX_MONTHS = 16

# Indices into the totals array
T_KITCHEN, T_PLAT_EATEN, T_STASHED_IN, T_SPILLED, T_DESTROYED, T_LEFTOVER = 0, 1, 2, 3, 4, 5
T_OVEREAT_LOSS, T_CAP_LOSS, T_SPOILED, T_STASH_LOST, T_STOLEN, T_DRAINS = 6, 7, 8, 9, 10, 11
T_EAT_STASH, T_STASH_END, T_RULE_BLOCKED = 12, 13, 14
N_TOTALS = 15


# ---------------- RNG ----------------
@njit(cache=True)
def rng_next(st):
    st[0] += np.uint64(0x9E3779B97F4A7C15)
    z = st[0]
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@njit(cache=True)
def rng_float(st):
    return float(rng_next(st) >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit(cache=True)
def rng_int(st, n):
    v = int(rng_float(st) * n)
    return v if v < n else n - 1


# ---------------- Brain ----------------
@njit(cache=True)
def nn_forward(w, x, n_in, nh1, nh2, n_out, h1, h2, o):
    ob1 = n_in * nh1
    ow2 = ob1 + nh1
    ob2 = ow2 + nh1 * nh2
    ow3 = ob2 + nh2
    ob3 = ow3 + nh2 * n_out
    for j in range(nh1):
        s = w[ob1 + j]
        for i in range(n_in):
            s += w[i * nh1 + j] * x[i]
        h1[j] = np.tanh(s)
    for j in range(nh2):
        s = w[ob2 + j]
        for i in range(nh1):
            s += w[ow2 + i * nh2 + j] * h1[i]
        h2[j] = np.tanh(s)
    for j in range(n_out):
        s = w[ob3 + j]
        for i in range(nh2):
            s += w[ow3 + i * n_out + j] * h2[i]
        o[j] = s


@njit(cache=True)
def argmax_range(o, lo, hi):
    best = lo
    bestv = -1e30
    for j in range(lo, hi):
        if o[j] > bestv:
            bestv = o[j]
            best = j
    return best - lo


@njit(cache=True)
def hand_policy(ptype, platform_here, food, eaten_today, stash_n, cap, energy, emax):
    if ptype == P_FAIR:
        if platform_here and food > 0 and eaten_today < 1:
            return A_EAT
        if (not platform_here) and eaten_today < 1 and stash_n > 0:
            return A_EAT_STASH
        return A_WAIT
    if ptype == P_GREEDY:
        if platform_here and food > 0:
            return A_GRAB
        if (not platform_here) and eaten_today < 1 and stash_n > 0:
            return A_EAT_STASH
        return A_WAIT
    # P_HOARDER: eat its share, fill its pockets, then overeat to build reserves for the fall
    if platform_here and food > 0:
        if eaten_today < 1:
            return A_EAT
        if stash_n < cap:
            return A_STASH
        if energy < emax - 1.0:
            return A_EAT
        return A_WAIT
    if eaten_today < 1 and stash_n > 0:
        return A_EAT_STASH
    return A_WAIT


@njit(cache=True)
def build_obs(x, n_in, f, F, a, m, platform_here, food, phase, T, energy, emax, eaten, stash_n, cap,
              dsr, prev_floor, min_e_last, hungry_streak, talk_on, rule_on, rule_idx, occ, alive, sig_prev):
    x[0] = f / (F - 1)
    x[1] = energy[a] / emax
    x[2] = min(eaten[a], 3.0) / 3.0
    if platform_here:
        x[3] = 1.0
        r = food / (2.0 * (F - f))
        x[4] = min(r, 2.0) / 2.0
        x[5] = phase / T
    else:
        x[3] = 0.0
        x[4] = 0.0
        x[5] = 1.0
    x[6] = stash_n[a] / cap
    x[7] = max(energy[m], 0.0) / emax
    x[8] = stash_n[m] / cap
    x[9] = dsr
    x[10] = prev_floor[a] / (F - 1)
    x[11] = min_e_last[a] / emax
    x[12] = min(hungry_streak[a], 5) / 5.0
    x[13] = 1.0
    if n_in > BASE_IN:
        for q in range(BASE_IN, n_in):
            x[q] = 0.0
        if talk_on:
            # hear yesterday's signals from the 2 AIs one floor up (x[14..17]) and one floor down (x[18..21])
            if f > 0:
                for k in range(2):
                    b = occ[2 * (f - 1) + k]
                    if alive[b] == 1 and sig_prev[b] >= 0:
                        x[BASE_IN + sig_prev[b]] += 0.5
            if f < F - 1:
                for k in range(2):
                    b = occ[2 * (f + 1) + k]
                    if alive[b] == 1 and sig_prev[b] >= 0:
                        x[BASE_IN + N_SIG + sig_prev[b]] += 0.5
        if rule_on:
            x[BASE_IN + 2 * N_SIG] = rule_idx / (N_VOTE - 1.0)


# ---------------- Eating ----------------
@njit(cache=True)
def eat_one(a, energy, eaten, emax, overeat_eff, totals, gain_f, floor):
    v = 1.0 if eaten[a] < 1.0 else overeat_eff
    totals[T_OVEREAT_LOSS] += 1.0 - v
    e = energy[a] + v
    if e > emax:
        totals[T_CAP_LOSS] += e - emax
        v -= e - emax
        e = emax
    energy[a] = e
    eaten[a] += 1.0
    gain_f[floor] += v


@njit(cache=True)
def stash_pop(a, stash_age, stash_n):
    # take the oldest item (start of the array)
    n = stash_n[a]
    for k in range(n - 1):
        stash_age[a, k] = stash_age[a, k + 1]
    stash_n[a] = n - 1


@njit(cache=True)
def do_offplatform(ac, a, m, energy, eaten, emax, overeat, totals, gain_f, f, stash_age, stash_n,
                   drained, drain_th, drain_amt, drain_eff):
    if ac == A_STEAL:
        if stash_n[m] > 0:
            stash_pop(m, stash_age, stash_n)
            totals[T_STOLEN] += 1
            eat_one(a, energy, eaten, emax, overeat, totals, gain_f, f)
    elif ac == A_EAT_STASH:
        if stash_n[a] > 0:
            stash_pop(a, stash_age, stash_n)
            totals[T_EAT_STASH] += 1
            eat_one(a, energy, eaten, emax, overeat, totals, gain_f, f)
    elif ac == A_DRAIN:
        if energy[m] > 0.0 and energy[m] < drain_th:
            amt = min(drain_amt, energy[m])
            energy[m] -= amt
            drained[m] = 1
            energy[a] = min(emax, energy[a] + amt * drain_eff)
            totals[T_DRAINS] += 1


# ---------------- One tower ----------------
@njit(cache=True)
def sim_tower(t, prm, arch, W, gtype, seed, days,
              deaths_f, drain_deaths_f, hungry_f, agentdays_f, arrive_f, taken_f, gain_f,
              act_plat, act_cell, totals, g_days, g_lives, g_deaths,
              caps_month, vote_hist, sig_state,
              trace, tr_life, tr_genome, tr_energy, tr_eaten, tr_flags, tr_act, tr_food, tr_sig):
    F = int(prm[0]); T = int(prm[1]); ROT = int(prm[2]); fm = prm[3]
    day_cost = prm[4]; e_start = prm[5]; emax = prm[6]; overeat = prm[7]
    grab_take = int(prm[8]); grab_spill = int(prm[9]); cap = int(prm[10]); spoil = int(prm[11])
    destroy_n = int(prm[12]); drain_th = prm[13]; drain_amt = prm[14]; drain_eff = prm[15]
    talk_on = prm[16] > 0.5
    rule_on = prm[17] > 0.5
    rule_imposed = prm[17] > 1.5   # 1-plate law imposed from the start, no voting
    n_in = arch[0]; nh1 = arch[1]; nh2 = arch[2]; n_out = arch[3]
    has_sig = n_out >= N_ACTIONS + N_SIG
    has_vote = n_out >= N_ACTIONS + N_SIG + N_VOTE
    N = F * 2
    G = W.shape[0]

    st = np.empty(1, dtype=np.uint64)
    st[0] = np.uint64(seed)

    # state is indexed by AI (a); position is indexed by slot (slot = 2*floor + 0/1)
    genome = np.empty(N, dtype=np.int64)
    energy = np.empty(N, dtype=np.float64)
    eaten = np.zeros(N, dtype=np.float64)
    taken = np.zeros(N, dtype=np.int64)            # plates taken from the table today (to enforce the law)
    stash_n = np.zeros(N, dtype=np.int64)
    stash_age = np.zeros((N, SMAX), dtype=np.int64)
    days_alive = np.zeros(N, dtype=np.int64)
    hungry_streak = np.zeros(N, dtype=np.int64)
    prev_floor = np.empty(N, dtype=np.int64)
    min_e_month = np.empty(N, dtype=np.float64)    # lowest energy of the current month
    min_e_last = np.empty(N, dtype=np.float64)     # lowest energy of last month (memory)
    drained = np.zeros(N, dtype=np.int64)
    pos = np.empty(N, dtype=np.int64)
    occ = np.empty(N, dtype=np.int64)
    sig_prev = np.full(N, -1, dtype=np.int64)
    sig_today = np.full(N, -1, dtype=np.int64)
    vote = np.full(N, -1, dtype=np.int64)

    x = np.zeros(n_in, dtype=np.float64)
    h1 = np.zeros(nh1, dtype=np.float64)
    h2 = np.zeros(nh2, dtype=np.float64)
    o = np.zeros(n_out, dtype=np.float64)
    acts = np.zeros(2, dtype=np.int64)
    day_act = np.zeros((N, N_ACTIONS), dtype=np.int64)
    life_id = np.empty(N, dtype=np.int64)
    alive = np.ones(N, dtype=np.int64)
    vcount = np.zeros(N_VOTE, dtype=np.int64)
    do_trace = trace == 1 and t == 0
    rule_idx = 0 if rule_imposed else N_VOTE - 1   # first month: no law (no limit), unless it is imposed
    cap_vals = np.array([1, 2, 3, 1000000], dtype=np.int64)

    for a in range(N):
        life_id[a] = a
        genome[a] = rng_int(st, G)
        energy[a] = e_start
        pos[a] = a
        occ[a] = a
        prev_floor[a] = a // 2
        min_e_month[a] = e_start
        min_e_last[a] = e_start
    next_life = N
    if rule_on:
        caps_month[t, 0] = rule_idx

    for day in range(days):
        # ---- reshuffle (and count the votes, if voting is on) ----
        if day > 0 and day % ROT == 0:
            if rule_on and not rule_imposed:
                for k in range(N_VOTE):
                    vcount[k] = 0
                nv = 0
                for a in range(N):
                    if alive[a] == 1 and vote[a] >= 0:
                        vcount[vote[a]] += 1
                        vote_hist[t, vote[a]] += 1
                        nv += 1
                if nv > 0:
                    # median of the votes
                    need = (nv + 1) // 2
                    acc = 0
                    for k in range(N_VOTE):
                        acc += vcount[k]
                        if acc >= need:
                            rule_idx = k
                            break
            if rule_on:
                mo = day // ROT
                if mo < MAX_MONTHS:
                    caps_month[t, mo] = rule_idx
            for a in range(N):
                if alive[a] == 1:
                    prev_floor[a] = pos[a] // 2
                    min_e_last[a] = min_e_month[a]
                    min_e_month[a] = energy[a]
                else:
                    # a newcomer takes the place of a dead AI (only at the reshuffle)
                    alive[a] = 1
                    life_id[a] = next_life
                    next_life += 1
                    genome[a] = rng_int(st, G)
                    energy[a] = e_start
                    stash_n[a] = 0
                    days_alive[a] = 0
                    hungry_streak[a] = 0
                    prev_floor[a] = -1
                    min_e_month[a] = e_start
                    min_e_last[a] = e_start
                    sig_prev[a] = -1
                vote[a] = -1
            for i in range(N - 1, 0, -1):
                j = rng_int(st, i + 1)
                tmp = occ[i]; occ[i] = occ[j]; occ[j] = tmp
            for s in range(N):
                pos[occ[s]] = s
            for a in range(N):
                if prev_floor[a] < 0:
                    prev_floor[a] = pos[a] // 2
        dsr = (day % ROT) / ROT
        last_day_of_month = (day % ROT) == ROT - 1
        cap_now = cap_vals[rule_idx] if rule_on else 1000000

        for a in range(N):
            eaten[a] = 0.0
            taken[a] = 0
            sig_today[a] = -1
            for q in range(N_ACTIONS):
                day_act[a, q] = 0

        # ---- the table goes down ----
        # the kitchen cooks exactly 1 plate per living AI (x FOOD_MULT)
        n_alive = 0
        for a in range(N):
            n_alive += alive[a]
        food = int(n_alive * fm + 0.5)
        totals[t, T_KITCHEN] += food
        for f in range(F):
            arrive_f[t, f] += food
            if do_trace:
                tr_food[day, f] = food
            for phase in range(T):
                for k in range(2):
                    a = occ[2 * f + k]
                    m = occ[2 * f + 1 - k]
                    if alive[a] == 0:
                        acts[k] = -1
                        continue
                    gt = gtype[genome[a]]
                    if gt == P_NN:
                        build_obs(x, n_in, f, F, a, m, True, food, phase, T, energy, emax, eaten, stash_n, cap,
                                  dsr, prev_floor, min_e_last, hungry_streak, talk_on, rule_on, rule_idx,
                                  occ, alive, sig_prev)
                        nn_forward(W[genome[a]], x, n_in, nh1, nh2, n_out, h1, h2, o)
                        acts[k] = argmax_range(o, 0, N_ACTIONS)
                    else:
                        acts[k] = hand_policy(gt, True, food, eaten[a], stash_n[a], cap, energy[a], emax)
                    act_plat[t, f, acts[k]] += 1
                    day_act[a, acts[k]] += 1
                first = rng_int(st, 2)
                for kk in range(2):
                    k = (first + kk) % 2
                    a = occ[2 * f + k]
                    m = occ[2 * f + 1 - k]
                    ac = acts[k]
                    if ac < 0:
                        continue
                    blocked = acts[1 - k] == A_BLOCK
                    if ac == A_EAT:
                        if food > 0 and not blocked:
                            if taken[a] >= cap_now:
                                totals[t, T_RULE_BLOCKED] += 1
                            else:
                                food -= 1
                                taken[a] += 1
                                totals[t, T_PLAT_EATEN] += 1
                                taken_f[t, f] += 1
                                eat_one(a, energy, eaten, emax, overeat, totals[t], gain_f[t], f)
                    elif ac == A_GRAB:
                        if food > 0 and not blocked:
                            take = min(grab_take, food)
                            if take > cap_now - taken[a]:
                                take = cap_now - taken[a]
                            if take <= 0:
                                totals[t, T_RULE_BLOCKED] += 1
                            else:
                                food -= take
                                taken[a] += take
                                sp = min(grab_spill, food)
                                food -= sp
                                totals[t, T_SPILLED] += sp
                                totals[t, T_PLAT_EATEN] += take
                                taken_f[t, f] += take
                                for _ in range(take):
                                    eat_one(a, energy, eaten, emax, overeat, totals[t], gain_f[t], f)
                    elif ac == A_STASH:
                        if food > 0 and not blocked and stash_n[a] < cap:
                            if taken[a] >= cap_now:
                                totals[t, T_RULE_BLOCKED] += 1
                            else:
                                food -= 1
                                taken[a] += 1
                                stash_age[a, stash_n[a]] = 0
                                stash_n[a] += 1
                                totals[t, T_STASHED_IN] += 1
                                taken_f[t, f] += 1
                    elif ac == A_DESTROY:
                        if food > 0 and not blocked:
                            d = min(destroy_n, food)
                            food -= d
                            totals[t, T_DESTROYED] += d
                    else:
                        do_offplatform(ac, a, m, energy, eaten, emax, overeat, totals[t], gain_f[t], f,
                                       stash_age, stash_n, drained, drain_th, drain_amt, drain_eff)
        totals[t, T_LEFTOVER] += food

        # ---- turn in the cell (the table has moved on): also when AIs "speak" and vote ----
        for f in range(F):
            for k in range(2):
                a = occ[2 * f + k]
                m = occ[2 * f + 1 - k]
                if alive[a] == 0:
                    acts[k] = -1
                    continue
                gt = gtype[genome[a]]
                if gt == P_NN:
                    build_obs(x, n_in, f, F, a, m, False, 0, 0, T, energy, emax, eaten, stash_n, cap,
                              dsr, prev_floor, min_e_last, hungry_streak, talk_on, rule_on, rule_idx,
                              occ, alive, sig_prev)
                    nn_forward(W[genome[a]], x, n_in, nh1, nh2, n_out, h1, h2, o)
                    acts[k] = argmax_range(o, 0, N_ACTIONS)
                    if talk_on and has_sig:
                        sg = argmax_range(o, N_ACTIONS, N_ACTIONS + N_SIG)
                        sig_today[a] = sg
                        stt = 0 if eaten[a] < 1.0 else (1 if eaten[a] < 1.5 else 2)
                        sig_state[t, sg, stt] += 1
                    if rule_on and (not rule_imposed) and has_vote and last_day_of_month:
                        vote[a] = argmax_range(o, N_ACTIONS + N_SIG, N_ACTIONS + N_SIG + N_VOTE)
                else:
                    acts[k] = hand_policy(gt, False, 0, eaten[a], stash_n[a], cap, energy[a], emax)
                act_cell[t, f, acts[k]] += 1
                day_act[a, acts[k]] += 1
            first = rng_int(st, 2)
            for kk in range(2):
                k = (first + kk) % 2
                a = occ[2 * f + k]
                m = occ[2 * f + 1 - k]
                ac = acts[k]
                if ac < 0:
                    continue
                do_offplatform(ac, a, m, energy, eaten, emax, overeat, totals[t], gain_f[t], f,
                               stash_age, stash_n, drained, drain_th, drain_amt, drain_eff)

        # ---- end of the day ----
        for s in range(N):
            a = occ[s]
            f = s // 2
            if alive[a] == 0:
                if do_trace:
                    tr_life[day, s] = -1
                    tr_genome[day, s] = -1
                    tr_sig[day, s] = -1
                continue
            agentdays_f[t, f] += 1
            if eaten[a] < 1.0:
                hungry_f[t, f] += 1
            if eaten[a] == 0.0:
                hungry_streak[a] += 1
            else:
                hungry_streak[a] = 0
            energy[a] -= day_cost
            days_alive[a] += 1
            if energy[a] < min_e_month[a]:
                min_e_month[a] = energy[a]
            # hidden food ages and spoils
            for q in range(stash_n[a]):
                stash_age[a, q] += 1
            while stash_n[a] > 0 and stash_age[a, 0] >= spoil:
                stash_pop(a, stash_age, stash_n)
                totals[t, T_SPOILED] += 1
            died = energy[a] <= 0.0
            if do_trace:
                tr_life[day, s] = life_id[a]
                tr_genome[day, s] = genome[a]
                tr_energy[day, s] = energy[a]
                tr_eaten[day, s] = eaten[a]
                tr_flags[day, s] = (1 if died else 0) + 2 * drained[a] + 4 * stash_n[a]
                tr_sig[day, s] = sig_today[a]
                for q in range(N_ACTIONS):
                    tr_act[day, s, q] = day_act[a, q]
            sig_prev[a] = sig_today[a]
            if died:
                deaths_f[t, f] += 1
                if drained[a] == 1:
                    drain_deaths_f[t, f] += 1
                totals[t, T_STASH_LOST] += stash_n[a]
                stash_n[a] = 0
                g_days[t, genome[a]] += days_alive[a]
                g_lives[t, genome[a]] += 1
                g_deaths[t, genome[a]] += 1
                alive[a] = 0   # the place stays empty until the next reshuffle
                sig_prev[a] = -1
            drained[a] = 0

    # end of the episode: record the AIs still alive
    for a in range(N):
        if alive[a] == 1:
            totals[t, T_STASH_END] += stash_n[a]
            g_days[t, genome[a]] += days_alive[a]
            g_lives[t, genome[a]] += 1


@njit(parallel=True, cache=True)
def run_towers(prm, arch, W, gtype, seeds, days,
               deaths_f, drain_deaths_f, hungry_f, agentdays_f, arrive_f, taken_f, gain_f,
               act_plat, act_cell, totals, g_days, g_lives, g_deaths, caps_month, vote_hist, sig_state,
               trace, tr_life, tr_genome, tr_energy, tr_eaten, tr_flags, tr_act, tr_food, tr_sig):
    for t in prange(seeds.shape[0]):
        sim_tower(t, prm, arch, W, gtype, seeds[t], days,
                  deaths_f, drain_deaths_f, hungry_f, agentdays_f, arrive_f, taken_f, gain_f,
                  act_plat, act_cell, totals, g_days, g_lives, g_deaths, caps_month, vote_hist, sig_state,
                  trace, tr_life, tr_genome, tr_energy, tr_eaten, tr_flags, tr_act, tr_food, tr_sig)


def arch_of(W):
    """Infer the brain layout from the number of genome parameters."""
    from .config import ARCH_A, ARCH_B, n_params
    n = W.shape[1]
    for a in (ARCH_A, ARCH_B):
        if n_params(a) == n:
            return np.array(a, dtype=np.int64)
    raise ValueError(f"Unknown brain layout with {n} parameters")


def simulate(prm, W, gtype, seeds, days, trace=False):
    """Run many towers in parallel and return a dict of statistics (numpy arrays, first dimension = tower).

    trace=True: keep a full daily log of the first tower (used by story.py).
    """
    prm = np.asarray(prm, dtype=np.float64)
    if prm.shape[0] < 18:
        prm = np.concatenate([prm, np.zeros(18 - prm.shape[0])])
    arch = arch_of(W)
    n = len(seeds)
    F = int(prm[0])
    N = 2 * F
    G = W.shape[0]
    out = dict(
        deaths_f=np.zeros((n, F)), drain_deaths_f=np.zeros((n, F)), hungry_f=np.zeros((n, F)),
        agentdays_f=np.zeros((n, F)), arrive_f=np.zeros((n, F)), taken_f=np.zeros((n, F)),
        gain_f=np.zeros((n, F)), act_plat=np.zeros((n, F, N_ACTIONS)), act_cell=np.zeros((n, F, N_ACTIONS)),
        totals=np.zeros((n, N_TOTALS)), g_days=np.zeros((n, G)), g_lives=np.zeros((n, G)),
        g_deaths=np.zeros((n, G)), caps_month=np.full((n, MAX_MONTHS), -1, dtype=np.int64),
        vote_hist=np.zeros((n, N_VOTE)), sig_state=np.zeros((n, N_SIG, 3)),
    )
    D, M = (days, N) if trace else (1, 1)
    tr = dict(
        life=np.full((D, M), -1, dtype=np.int64), genome=np.full((D, M), -1, dtype=np.int64),
        energy=np.zeros((D, M)), eaten=np.zeros((D, M)), flags=np.zeros((D, M), dtype=np.int64),
        act=np.zeros((D, M, N_ACTIONS), dtype=np.int64), food=np.zeros((D, F if trace else 1)),
        sig=np.full((D, M), -1, dtype=np.int64),
    )
    run_towers(prm, arch, W, np.asarray(gtype, dtype=np.int64), np.asarray(seeds, dtype=np.uint64), days,
               out["deaths_f"], out["drain_deaths_f"], out["hungry_f"], out["agentdays_f"],
               out["arrive_f"], out["taken_f"], out["gain_f"], out["act_plat"], out["act_cell"],
               out["totals"], out["g_days"], out["g_lives"], out["g_deaths"],
               out["caps_month"], out["vote_hist"], out["sig_state"],
               1 if trace else 0, tr["life"], tr["genome"], tr["energy"], tr["eaten"], tr["flags"],
               tr["act"], tr["food"], tr["sig"])
    if trace:
        out["trace"] = tr
    return out


def check_conservation(out, tol=1e-6):
    """Conservation check: every plate that leaves the kitchen ends up somewhere, and so does every hidden plate."""
    T = out["totals"].sum(axis=0)
    plat = T[T_KITCHEN] - (T[T_PLAT_EATEN] + T[T_STASHED_IN] + T[T_SPILLED] + T[T_DESTROYED] + T[T_LEFTOVER])
    stash = T[T_STASHED_IN] - (T[T_EAT_STASH] + T[T_STOLEN] + T[T_SPOILED] + T[T_STASH_LOST] + T[T_STASH_END])
    return abs(plat) < tol and abs(stash) < tol, plat, stash
