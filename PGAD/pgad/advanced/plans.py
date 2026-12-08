"""Write reproducible candidate grids using the archived validation leaders."""

import itertools

import numpy as np

from ..config import spec_for
from ..data import HOME
from ..io import save_json
from .screen import read

PLAN = HOME / "config/etapa3"


def baseline(task, run, family):
    value = read(HOME / f"runs/{run}/{task}/confirmation/{family}.json")
    return value["variants"][value["selected"]]["spec"]


def local(**options):
    return dict(dict(model="local-linear", view="raw", ratio=0, window=4,
                     metric=[1, 1, 1, 1], neighbors=32, order=2, bandwidth=0.65,
                     power=2.0, ridge=0.01, trend=None, residual_weight=1), **options)


def rule(**options):
    return dict(dict(model="light-rule", view="raw", ratio=0, window=4, memory=0,
                     velocity=0, co2=0, temperature=0, class_cost=1, softness=9), **options)


def ccpp():
    specs = [local(neighbors=n, metric=[1, v, ap, rh], ridge=r)
             for n, v, ap, rh, r in itertools.product(
                 [12, 32, 80], [1, 2.5], [0.4, 1, 1.9], [0.45, 1, 1.9],
                 [None, 0.006])]
    rng = np.random.default_rng(320)
    for _ in range(75):
        specs.append(local(
            neighbors=int(rng.choice([8, 16, 24, 48, 72, 120])),
            metric=[1, *np.exp(rng.uniform(-1.6, 1.6, size=3)).round(4).tolist()],
            ridge=rng.choice([0.001, 0.01, 0.035, 0.1]),
            bandwidth=rng.choice([0.35, 0.55, 0.85, 1.15]),
            power=rng.choice([1.0, 2.0, 3.0, 5.0]), order=int(rng.choice([1, 2, 4])),
            trend=rng.choice([None, 0.001, 1.0]),
        ))
    specs += [local(view="physical", metric=[1, 2, 1, 1, 0.5, 0.45, 0.45, 0.35, 0.3, 0.5, 0.35],
                    neighbors=n, ridge=r, trend=trend)
              for n, r, trend in itertools.product([16, 48, 96], [0.001, 0.03], [None, 0.01])]
    return specs


def occupancy():
    specs = [rule(co2=c, temperature=t, class_cost=w)
             for c, t, w in itertools.product(
                 [0, 0.01, 0.03, -0.01, -0.03], [0, 5, -5, 15, -15], [0.75, 1, 1.5, 3])]
    specs += [rule(view="temporal", window=z, memory=m, velocity=v, co2=c)
              for z, m, v, c in itertools.product([2, 4, 8], [-0.2, 0, 0.2, 0.4],
                                                 [-0.2, 0.15, 0.35], [0, 0.02])]
    anchor = baseline("occupancy", "etapa2-refino2", "xgb")
    specs += [dict(anchor, view="temporal", window=z, depth=d, trees=n, boost_lr=lr)
              for z, d, n, lr in itertools.product([2, 4, 8, 16, 30], [2, 3],
                                                 [32, 72], [0.08, 0.16])]
    specs += [dict(anchor, model=name, view=view, depth=d, trees=n, leaf=leaf)
              for name, view, d, n, leaf in itertools.product(
                  ["extra", "cat"], ["raw", "temporal"], [2, 4], [48, 120], [2, 5])]
    return specs


if __name__ == "__main__":
    for task, fn in [("ccpp", ccpp), ("occupancy", occupancy)]:
        save_json(PLAN / f"{task}-triagem.json", fn())
