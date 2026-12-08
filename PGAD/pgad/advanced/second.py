"""Tune boosting and test dense residual kernels independently of local ridge."""

import itertools

import numpy as np

from ..io import save_json
from .plans import PLAN


def boosted(backend, view="raw", trend=None, **params):
    return dict(model="boosted", backend=backend, view=view, ratio=0, window=4,
                trend=trend, params=params)


def trees():
    recipes = []
    for depth, rate, view in itertools.product([5, 7, 9, 11], [0.035, 0.075], ["raw", "physical"]):
        recipes.append(boosted("xgb", view, max_depth=depth, n_estimators=750,
                               learning_rate=rate, max_bin=512, min_child_weight=3))
    rng = np.random.default_rng(913)
    for _ in range(36):
        view = str(rng.choice(["raw", "raw", "physical"]))
        depth = int(rng.choice([5, 6, 7, 8, 9, 10, 12]))
        rate = float(rng.choice([0.024, 0.04, 0.055, 0.08]))
        n = int(rng.choice([450, 750, 1100]))
        if len(recipes) % 3 == 0:
            recipes.append(boosted("cat", view, depth=min(depth, 10), iterations=n,
                                   learning_rate=rate, l2_leaf_reg=float(rng.choice([1, 3, 10])),
                                   border_count=int(rng.choice([128, 254])),
                                   grow_policy=str(rng.choice(["SymmetricTree", "Depthwise"]))))
        elif len(recipes) % 3 == 1:
            recipes.append(boosted("xgb", view, trend=rng.choice([None, 0.5]),
                                   max_depth=depth, n_estimators=n, learning_rate=rate,
                                   subsample=float(rng.choice([0.7, 0.85, 1])),
                                   max_bin=int(rng.choice([256, 512, 1024])),
                                   min_child_weight=int(rng.choice([1, 3, 7])),
                                   reg_lambda=float(rng.choice([0.1, 1, 5, 12]))))
        else:
            recipes.append(boosted("lgbm", view, trend=rng.choice([None, 0.5]),
                                   max_depth=depth, n_estimators=n, learning_rate=rate,
                                   num_leaves=int(rng.choice([31, 63, 95, 127])),
                                   min_child_samples=int(rng.choice([4, 8, 14])),
                                   max_bin=int(rng.choice([127, 255, 511]))))
    return recipes


def kernels():
    return [dict(model="kernel-ridge", view="raw", window=4, ratio=0,
                 metric=metric, length=length, nugget=nugget, kernel=kernel,
                 broad_length=2.0, broad_weight=1.0, trend=0.1, residual_weight=1)
            for metric, length, nugget, kernel in itertools.product(
                [[1, 2.0, 0.6, 0.6], [1, 3.5, 1.0, 0.45]], [0.28, 0.62, 1.25],
                [0.1, 0.5], ["matern32", "rbf"])]


if __name__ == "__main__":
    save_json(PLAN / "ccpp-arvores.json", trees())
    save_json(PLAN / "ccpp-kernels.json", kernels())
