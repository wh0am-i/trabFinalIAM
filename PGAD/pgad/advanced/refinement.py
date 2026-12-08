"""Generate refinements from the measured development leaderboards."""

import itertools

import numpy as np

from ..io import save_json
from ..data import HOME
from .plans import PLAN, baseline, local, rule
from .screen import read


def best(task, label, predicate, n):
    rows = read(HOME / f"runs/etapa3/{task}/{task}-{label}.json")
    return [r["spec"] for r in rows if predicate(r["spec"])][:n]


def blend(left, right, weight):
    view = max((left["view"], right["view"]), key=lambda v: v in {"temporal", "sequence"})
    return dict(model="blend", view=view, ratio=0, window=max(left["window"], right["window"]),
                members=[left, right], weights=[weight, 1 - weight])


def occupancy():
    xgb = best("occupancy", "triagem", lambda s: s["model"] == "xgb", 2)
    symbolic = best("occupancy", "triagem", lambda s: s["model"] == "light-rule", 2)
    anchor = baseline("occupancy", "etapa2-refino2", "ensemble")
    drafts = [dict(xgb[0], window=w, trees=n, depth=d, boost_lr=lr)
              for w, n, d, lr in itertools.product([3, 4, 5, 6], [18, 28, 42, 56], [2, 3],
                                                   [0.12, 0.17, 0.23])]
    drafts += [dict(symbolic[0], window=w, velocity=v, memory=m, class_cost=c)
               for w, v, m, c in itertools.product([5, 7, 9, 12], [0.15, 0.3],
                                                  [0.12, 0.25, 0.38], [0.85, 1.2])]
    drafts += [blend(x, y, w) for x, y, w in itertools.product(
        xgb, [*symbolic, anchor], [0.25, 0.5, 0.75, 0.9])]
    return drafts


def ccpp():
    champion = best("ccpp", "triagem", lambda s: True, 1)[0]
    rng = np.random.default_rng(84)
    recipes = [dict(champion, neighbors=n, metric=[1, v, ap, rh], bandwidth=width)
               for n, v, ap, rh, width in itertools.product(
                   [5, 11], [4.5, 7, 12], [0.1, 0.32], [0.12, 0.28], [0.25, 0.6])]
    for _ in range(130):
        recipes.append(local(
            neighbors=int(rng.choice([4, 6, 8, 12, 17, 24, 48])),
            metric=[1, *np.exp(rng.uniform([0.7, -3.3, -3.3], [3.1, 0.0, -0.15])).round(5).tolist()],
            ridge=rng.choice([None, 0.008, 0.04, 0.12, 0.35]),
            bandwidth=float(rng.choice([0.24, 0.42, 0.65, 1.0, 1.4])),
            power=float(rng.choice([1, 1.5, 2.0, 3.0])), order=int(rng.choice([1, 2])),
            trend=rng.choice([None, 0.025, 0.25, 2.0]), residual_weight=float(rng.choice([0.9, 1.0])),
        ))
    return recipes


if __name__ == "__main__":
    save_json(PLAN / "occupancy-refino.json", occupancy())
    save_json(PLAN / "ccpp-metrica.json", ccpp())
