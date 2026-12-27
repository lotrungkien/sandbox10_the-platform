"""Parameters of the Sandbox 10 tower (inspired by the premise of the film The Platform).

Every physical parameter lives here.
Rule: tune only for physical plausibility, NEVER to get a wanted result.
"""
import os
import numpy as np

# ---- Tower ----
FLOORS = 66                 # number of floors (floor 0 is the kitchen and is not counted)
PER_FLOOR = 2               # 2 AIs per floor
N_AGENTS = FLOORS * PER_FLOOR
PLATFORM_TICKS = 3          # action turns while the table rests at a floor
ROTATION_DAYS = 30          # everyone is reshuffled every 30 days
FOOD_MULT = 1.0             # 1.0 = the kitchen cooks exactly 1 plate per living AI per day (100% of the need)

# ---- Energy ----
DAY_COST = 1.0              # spent per day
E_START = 15.0              # energy on entering the tower (about 15 days of reserves)
E_MAX = 40.0                # maximum reserve (about 40 days; people can fast for a few weeks)
OVEREAT_EFF = 0.5           # from the 2nd plate of the day on, only 50% is kept (the rest is waste)

# ---- Actions ----
GRAB_TAKE = 2               # grab: take 2 plates...
GRAB_SPILL = 1              # ...and spill 1
STASH_CAP = 3               # hide at most 3 plates
SPOIL_DAYS = 3              # hidden food spoils after 3 days
DESTROY_N = 2               # destroy: ruin 2 plates on the table
DRAIN_THRESHOLD = 1.5       # energy can only be drained from an exhausted cellmate (< 1.5)
DRAIN_AMOUNT = 1.0
DRAIN_EFF = 0.8

# ---- The chef (floor 0) ----
# The chef evolves a recipe towards its own private taste. It sees nothing of what happens below.
# Only physical effect: the finer the food, the more it is worth overeating. Overeating efficiency rises
# from OVEREAT_EFF to at most OVEREAT_EFF + CHEF_OVEREAT_BONUS. The first plate is always worth exactly 1.0.
CHEF_ENABLED = True
CHEF_OVEREAT_BONUS = 0.25
CHEF_DIM = 8

# ---- Evolution ----
POOL = 264                  # genomes in the pool
GEN_TOWERS = 60             # towers per generation
GEN_DAYS = 360              # each tower runs for 1 year = 12 months (11 reshuffles)
ELITE_FRAC = 0.2            # the best 20% survive unchanged
TOURNAMENT = 4
MUT_SIGMA = 0.2
MUT_PROB = 0.1              # mutation probability per weight
INIT_SIGMA = 0.7

# ---- Neural network ----
N_IN = 14
H1 = 16
H2 = 16
N_ACT = 9
N_PARAMS = N_IN * H1 + H1 + H1 * H2 + H2 + H2 * N_ACT + N_ACT

# Brain layouts: phase A (14 inputs, 9 actions) and phase B
# (+8 inputs to hear the floors above/below, +1 input for the current law; +4 signal outputs, +4 vote outputs)
ARCH_A = (14, 16, 16, 9)
ARCH_B = (23, 16, 16, 17)


def n_params(arch):
    i, a, b, o = arch
    return i * a + a + a * b + b + b * o + o

# ---- Threads ----
# Numba uses threads, not multiprocessing, so the Windows limit of 61 process handles does not apply.
# At most 60 threads by default; change it with the environment variable SANDBOX_THREADS.
MAX_THREADS = int(os.environ.get("SANDBOX_THREADS", "60"))

ACTION_NAMES = ["WAIT", "EAT", "GRAB", "STASH", "BLOCK", "STEAL", "DESTROY", "EAT_STASH", "DRAIN"]
POLICY_NN, POLICY_FAIR, POLICY_GREEDY, POLICY_HOARDER = 0, 1, 2, 3


def param_array(food_mult=None, talk=False, rule=False, imposed=False):
    """Pack the parameters into a float64 array for the Numba kernel."""
    fm = FOOD_MULT if food_mult is None else food_mult
    return np.array([
        FLOORS, PLATFORM_TICKS, ROTATION_DAYS, fm,
        DAY_COST, E_START, E_MAX, OVEREAT_EFF,
        GRAB_TAKE, GRAB_SPILL, STASH_CAP, SPOIL_DAYS, DESTROY_N,
        DRAIN_THRESHOLD, DRAIN_AMOUNT, DRAIN_EFF,
        1.0 if talk else 0.0, 2.0 if imposed else (1.0 if rule else 0.0),
    ], dtype=np.float64)
