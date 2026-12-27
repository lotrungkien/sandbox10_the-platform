"""The chef: a separately evolving AI that only cares about the perfect dish.

The chef has a hidden ideal taste (target). Each generation it tries a small variation of the recipe
and keeps it if it is closer to the ideal (a 1+lambda evolution strategy).
The chef gets NO input from the tower: its indifference comes from structure, not from malice.
"""
import numpy as np

from .config import CHEF_DIM, OVEREAT_EFF, CHEF_OVEREAT_BONUS, CHEF_ENABLED


class Chef:
    def __init__(self, seed, enabled=CHEF_ENABLED):
        rng = np.random.default_rng(seed)
        self.enabled = enabled
        self.target = rng.uniform(-1, 1, CHEF_DIM)
        self.recipe = rng.uniform(-1, 1, CHEF_DIM)
        self.sigma = 0.006
        self.lam = 1

    def quality(self, r=None):
        r = self.recipe if r is None else r
        return float(np.exp(-np.sum((r - self.target) ** 2) / 2.0))

    def step(self, rng):
        """One chef generation: try lam recipes and keep the best one if it is an improvement."""
        best, bq = self.recipe, self.quality()
        for _ in range(self.lam):
            cand = self.recipe + rng.normal(0, self.sigma, CHEF_DIM)
            q = self.quality(cand)
            if q > bq:
                best, bq = cand, q
        self.recipe = best
        return bq

    def overeat_eff(self):
        if not self.enabled:
            return OVEREAT_EFF
        return OVEREAT_EFF + CHEF_OVEREAT_BONUS * self.quality()

    def state(self):
        return dict(chef_target=self.target, chef_recipe=self.recipe, chef_enabled=self.enabled)

    def load(self, d):
        self.target = d["chef_target"]
        self.recipe = d["chef_recipe"]
        self.enabled = bool(d["chef_enabled"])
