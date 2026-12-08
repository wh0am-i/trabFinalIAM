"""Focus CCPP computation on refinements of the same-vacuum experts."""

import itertools

import numpy as np

from ..io import save_json
from .plans import PLAN, baseline
from .refinement import best, blend


def candidates():
    exact = best("ccpp", "especialistas", lambda s: s["model"] == "exact-vacuum", 4)
    local = best("ccpp", "especialistas", lambda s: s["model"] == "local-linear", 2)
    old = baseline("ccpp", "etapa2-refino", "ensemble")
    rng = np.random.default_rng(471)
    rows = []
    for i in range(110):
        base = exact[i % len(exact)]
        metric = np.array(base["metric"]) * np.r_[1, np.exp(rng.uniform(-0.62, 0.62, 3))]
        rows.append(dict(base, metric=metric.round(5).tolist(),
                         exact_radius=float(rng.choice([0.55, 0.8, 1.1, 1.6, 3])),
                         exact_strength=float(rng.choice([0.8, 0.94, 1])),
                         ridge=float(rng.choice([0.045, 0.12, 0.23, 0.5, 1.0])),
                         trend=float(rng.choice([0.02, 0.06, 0.2, 0.6, 1.5])),
                         neighbors=int(rng.choice([5, 8, 11, 16, 22, 35])),
                         spline=int(rng.choice([4, 6, 9, 13]))))
    physical = [dict(s, view="physical", metric=[*s["metric"], 0.22, 0.38, 0.15, 0.36, 0.03, 0.03, 0.04],
                     exact_radius=radius, spline=knots)
                for s, radius, knots in itertools.product(exact, [0.7, 1.3], [4, 8])]
    blended = [blend(x, y, w) for x, y, w in itertools.product(
        exact[:3], [old, *local, exact[3]], [0.65, 0.8, 0.93])]
    gated = [dict(model="support-mix", view="raw", ratio=0, window=4, member=x, reference=old,
                  low=low, high=hi)
             for x, low, hi in itertools.product(exact[:2], [0.3, 0.55, 0.75], [0.86, 1.0])]
    return [*rows, *physical, *blended, *gated]


if __name__ == "__main__":
    save_json(PLAN / "ccpp-combinacoes.json", candidates())
