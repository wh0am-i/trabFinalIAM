"""Test high-resolution vacuum regimes and sparse, paired blends."""

import itertools

import numpy as np

from ..io import save_json
from .plans import PLAN, baseline
from .refinement import best, blend


def occupancy():
    temporal = best("occupancy", "refino", lambda s: s["model"] == "xgb", 3)
    rules = best("occupancy", "refino", lambda s: s["model"] == "light-rule", 4)
    anchor = baseline("occupancy", "etapa2-refino2", "ensemble")
    matched = [
        dict(temporal[0], view=view, method=method, ratio=ratio)
        for view, method, ratio in itertools.product(
            ["raw", "physical", "polynomial"], ["mixup", "local", "noise", "physics", "hard"],
            [0, 0.1, 0.25]
        ) if ratio or method == "mixup"
    ]
    mixtures = [blend(x, y, w) for x, y, w in itertools.product(
        temporal, [*rules, anchor], [0.35, 0.6, 0.8])]
    return [*matched, *mixtures]


def ccpp():
    local = best("ccpp", "metrica", lambda s: True, 4)
    anchor = baseline("ccpp", "etapa2-refino", "ensemble")
    gen = np.random.default_rng(720)
    recipes = []
    for _ in range(88):
        center = local[_ % len(local)]
        metric = (np.array(center["metric"]) * np.r_[1, np.exp(gen.uniform(-0.55, 0.55, 3))])
        recipes.append(dict(
            center, model="exact-vacuum" if _ % 2 else "local-linear",
            metric=metric.round(5).tolist(),
            neighbors=int(gen.choice([4, 6, 8, 11, 15])),
            ridge=gen.choice([None, 0.018, 0.06, 0.16, 0.33]),
            trend=gen.choice([None, 0.05, 0.25, 2.0]), spline=int(gen.choice([0, 4, 7])),
            exact_radius=float(gen.choice([0.25, 0.45, 0.6])),
            exact_strength=float(gen.choice([0.3, 0.7, 1])),
        ))
    recipes += [
        dict(model="regimes", view="raw", ratio=0, window=4,
             member=s, gate=g, span=n, strength=w)
        for s, g, n, w in itertools.product(local[:2], [6, 10], [9, 16], [0.35, 0.7])
    ]
    recipes += [
        blend(x, y, w) for x, y, w in itertools.product(
            local, [anchor, local[1]], [0.55, 0.7, 0.85, 0.95]
        ) if x != y
    ]
    return recipes


if __name__ == "__main__":
    save_json(PLAN / "occupancy-versoes.json", occupancy())
    save_json(PLAN / "ccpp-especialistas.json", ccpp())
