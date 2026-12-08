"""Stage 6 orchestration over the existing PGAD queue, OOF cache and workers."""

from datetime import date, datetime, time
from itertools import combinations
import json
import signal
import sqlite3

import numpy as np
from filelock import FileLock

from ..data import HOME
from ..etapa5 import plans, protocol as p, search as engine
from ..io import save_json
from ..last.queue import Queue
from .models import fit_model

ROOT = HOME / "runs/etapa6"
HISTORICAL = HOME / "runs/etapa5a"
DAY = date(2026, 12, 6)
SEARCH_END = datetime.combine(DAY, time(19, 47), p.TZ)
TRAIN_END = datetime.combine(DAY, time(19, 59, 55), p.TZ)
REPORT_END = datetime.combine(DAY, time(20, 10), p.TZ)
VIEWS = ("raw", "legacy", "physical", "nonlinear", "poly", "temporal")
SCENARIOS = ("light_low", "light_high", "co2", "noise", "drift")


def locate(task, spec, seed=42, protocol="primary"):
    n = 4 if protocol == "alternate" else 5
    for directory in (ROOT, HISTORICAL, HOME / "runs/etapa4"):
        path = p.cache_dir(directory, task, spec, seed, protocol)
        if all((path / f"fold-{i}.npz").exists() for i in range(n)):
            return path
    return None


def init(device):
    p.ROOT, p.TRAIN_END, p.REPORT_END = ROOT, TRAIN_END, REPORT_END
    p.locate = locate
    p.fit_model = fit_model
    p.worker.ROOT = ROOT
    p.worker.fit_model = fit_model
    p.worker.init(device)


def run_fold(row, seconds):
    task, spec = row["task"], json.loads(row["spec"])
    state, _, error = p.train(task, spec, row["seed"], row["protocol"], seconds)
    if state != "complete":
        return state, None, error
    work = evaluate_folds(task, p.records(locate(task, spec, row["seed"], row["protocol"])))
    return state, work, None


def evaluate_folds(task, blocks, fixed=None):
    stats = p.summary(task, blocks, fixed_cut=fixed)
    if task == "ccpp":
        return stats
    y = p.flatten(blocks, "target").astype(bool)
    cuts = [r["cut"] for r in stats["folds"]]
    scores = {cond: p.f1(y, np.concatenate([row[cond] >= cut for row, cut in zip(blocks, cuts, strict=True)]))
              for cond in SCENARIOS}
    average = float(np.mean(list(scores.values())))
    worst = min(scores.values())
    stats["stress_cv"] = scores
    stats["robust_score"] = .62 * stats["score"] + .13 * stats["prequential_f1"] + .15 * average + .10 * worst
    return stats


def generate():
    rng = np.random.default_rng(61042)
    occ = []
    subsets = [list(v) for n in range(1, 6) for v in combinations(range(5), n)]
    for mask in subsets:
        for view in ("raw", "nonlinear", "temporal"):
            take = mask
            if view == "temporal":
                take = mask + [i + offset for offset in (9, 14, 19, 24) for i in mask]
            elif view == "nonlinear":
                take = mask + [i + 9 for i in mask]
            for c in (.045, .27, 2.7):
                occ.append(plans.proposal("occupancy", "logit", view=view, take=take, C=c,
                                          window=12, scale="robust", penalty_type="l2", positive=1.4))
    for i in range(560):
        model = str(rng.choice(("additive", "logit", "lgbm", "extra"), p=(.54, .35, .07, .04)))
        view = str(rng.choice(VIEWS))
        ratio = float(rng.choice([0, 0, 0, .08, .15, .30, .5])) if view != "temporal" else 0.
        take = None
        if rng.random() < .6:
            mask = subsets[int(rng.integers(31))]
            take = mask + [i + off for off in (9, 14, 19, 24) for i in mask] if view == "temporal" else mask
        occ.append(plans.proposal("occupancy", model, view=view, take=take,
                                  method=str(rng.choice(("drift", "light-domain", "noise", "physics"))) if ratio else "local",
                                  ratio=ratio, synthetic_weight=float(rng.choice([.35, .65, 1])),
                                  C=float(np.exp(rng.uniform(-4.5, 3))), positive=float(np.exp(rng.uniform(-.4, .85))),
                                  scale=str(rng.choice(("robust", "standard"))), spline=int(rng.choice([4, 7, 12, 16, 20])),
                                  window=int(rng.choice([4, 6, 8, 12, 18, 24])),
                                  depth=int(rng.choice([3, 4, 5])), trees=96, boost_lr=.08,
                                  **({"penalty_type": str(rng.choice(("l1", "l2", "l2")))} if model == "logit" else {})))
    neural = []
    for family in ("embed", "residual", "tabm", "tcn", "gru", "nca"):
        for width, epoch in ((16, 18), (32, 18), (24, 33), (32, 36)):
            neural.append(plans.proposal("occupancy", family,
                view="sequence" if family in ("tcn", "gru") else ("physical" if width == 24 else "raw"),
                window=12 if epoch > 20 else 6, width=width, epochs=epoch, neighbors=10, dropout=.12))
    winners = p.read(HISTORICAL / "finalistas.json")["winners"]
    baselines = winners["ccpp"]["spec"]["members"]
    ccpp = []
    for i in range(195):
        base = baselines[i % 2]
        fresh = dict(base)
        if i < 48 and base["model"] == "vacuum-kernel":
            fresh["vacuum_matern"] = [.5, 2.5][i % 4 == 0]
            fresh["length"] = float(rng.choice([.42, .55, .65, .78, 1.02]))
        for k, settings in {
            "neighbors":[4,5,6,8,10,12,15], "bandwidth":[.40,.48,.55,.65,.72],
            "length":[.38,.49,.58,.62,.66,.72,.83], "nugget":[.17,.24,.30,.35,.43,.53],
            "spline":[4,5,6,7,8,10], "power":[1.25,1.5,1.75,2.], "ridge":[.04,.06,.09,.2,.5,1.],
            "residual_weight":[.9,.95,.97,1.,1.03], "exact_strength":[.68,.76,.8,.87,.92],
            "exact_radius":[1.8,2.5,3.2,4.], "trend":[.05,.12,.4,1.5,3.,4.,5.],
        }.items():
            if rng.random() < .24:
                fresh[k] = rng.choice(settings).item()
        if i % 3:
            fresh["metric"] = (np.asarray(base["metric"]) * np.exp(rng.normal(0, .13, 4))).round(7).tolist()
        ccpp.append(fresh)
    # Reuse completed recipes, including when a previous GPU-deferred recipe finished in 5A.
    for task, specs, spacing in (("occupancy", occ, 1), ("ccpp", ccpp, 4), ("occupancy", neural, 1)):
        for i, spec in enumerate(specs):
            yield task, spec, i * spacing
    with sqlite3.connect((p.OLD / "queue.sqlite").as_uri() + "?mode=ro", uri=True) as conn:
        for i,(raw,) in enumerate(conn.execute(
            "SELECT spec FROM trials WHERE task='occupancy' AND device='cuda' AND state='deferred' "
            "ORDER BY priority LIMIT 95")):
            yield "occupancy", json.loads(raw), 36 + i


def setup():
    p.ROOT, p.TRAIN_END, p.REPORT_END = ROOT, TRAIN_END, REPORT_END
    p.locate = locate
    engine.ROOT = ROOT
    engine.execute_job = run_fold
    engine.p.initialize = init


def main():
    setup()
    signal.signal(signal.SIGINT, lambda *_: setattr(engine, "STOP", True))
    signal.signal(signal.SIGTERM, lambda *_: setattr(engine, "STOP", True))
    ROOT.mkdir(exist_ok=True)
    with FileLock(str(ROOT / "writer.lock"), timeout=0):
        queue = Queue(ROOT / "queue.sqlite")
        started = p.now().isoformat()
        if not queue.stage("initial"):
            reused = []
            for task, spec, priority in generate():
                existing = locate(task, spec)
                if existing is None:
                    queue.add(task, "S", spec, priority)
                else:
                    reused.append(dict(task=task, spec=spec, path=str(existing.relative_to(HOME))))
            queue.stage("initial", "done")
            save_json(ROOT / "reuso-direto.json", reused)
        print(started, queue.counts(), flush=True)
        if p.now() < SEARCH_END and queue.counts("S").get("pending"):
            engine.train_loop(queue, "S", SEARCH_END, started)
        if not engine.STOP:
            from .finish import finish
            finish(queue, started)


if __name__ == "__main__":
    main()
