import numba
import numpy as np

from .config import MAX_THREADS


def setup_threads(n=None):
    """Set the number of Numba threads: min(60, threads of this machine) by default."""
    want = MAX_THREADS if n is None else n
    n_threads = max(1, min(want, numba.config.NUMBA_NUM_THREADS))
    numba.set_num_threads(n_threads)
    return n_threads


def make_seeds(base, n):
    rs = np.random.SeedSequence(base)
    return np.array([s.generate_state(1, dtype=np.uint64)[0] for s in rs.spawn(n)], dtype=np.uint64)
