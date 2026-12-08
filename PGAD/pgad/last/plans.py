"""Staged proposals and exact controls for the final study."""

import itertools
import json

import numpy as np

from ..config import spec_for
from ..data import HOME
from .models import device_for

TASKS = ("occupancy", "ccpp")
RATIOS = (.1, .25, .5, 1, 2, 5, 10)
METHODS = ("local", "mixup", "noise", "drift", "copula", "ctgan", "tvae", "diffusion",
           "physics", "hard", "local+physics", "noise+hard")
FAMILY = ("logit", "knn", "rf", "extra", "svm", "cat", "xgb", "lgbm", "skmlp", "mlp",
          "residual", "tabm", "rbf", "kan", "lnn", "moe", "embed", "nca", "additive",
          "pgad", "stack", "ensemble")
MAX_MODEL_SECONDS = 600
PREVIOUS = {"occupancy": "blend", "ccpp": "exact-vacuum"}


def read(path):
    return json.loads(path.read_text())


def archive_recipe(task, run, family):
    record = read(HOME / "runs" / run / task / "confirmation" / f"{family}.json")
    return record["variants"][record["selected"]]["spec"]


def archive(task, run, family):
    s = archive_recipe(task, run, family)
    return dict(model="archive", family=family, run=run, spec=s, view=s["view"], window=s["window"], ratio=0)


def proposal(task, cfg, name, **changes):
    s = spec_for(task, name, cfg)
    s.update(view="raw", window=8, epochs=16, trees=100, width=32, positive=1.,
             alpha=.1, scale="standard", ratio=0, synth_name="real")
    s.update(changes)
    return s


def local_base(task, cfg, **changes):
    archived = archive_recipe(task, "etapa3", PREVIOUS[task])
    s = proposal(task, cfg, "exact-vacuum", **{
        k: v for k,v in archived.items() if k not in {"synth_name"}
    })
    s.setdefault("length",.65)
    s.setdefault("nugget",.12)
    s.update(changes)
    return s


def cover(task, cfg):
    cls = task == "occupancy"
    yield archive(task, "etapa3", PREVIOUS[task])
    yield archive(task, "etapa2-refino", "ensemble")
    if cls:
        history = read(HOME.parent / "data/05_model_input/eixo_a_best_params.json")
        yield dict(model="legacy-LogisticRegression", view="legacy", ratio=0, window=1,
                   params=history["LogisticRegression"]["params"])
    extra = ("gru", "tcn") if cls else ("hybrid", "linear", "kernel-ridge", "local-linear", "exact-vacuum", "vacuum-kernel")
    names = tuple(n for n in FAMILY if cls or n != "logit") + extra
    # Deal out base controls by regime so the early queue covers all families.
    for view, ratio in [("raw",0), ("physical",0), ("raw",.25), ("physical",.25)]:
        for name in names:
            if cls and name in {"gru", "tcn"} and (ratio or view=="physical"):
                continue
            if not cls and name == "hybrid" and view == "raw":
                # Hybrid needs the physical terms after the raw sensors.
                continue
            changes = {}
            if name in {"exact-vacuum", "local-linear", "vacuum-kernel", "kernel-ridge"}:
                changes = dict(metric=([1,15,.42,.24] if view=="raw" else [1,15,.42,.24,.16,.2,.1,.2,.05,.05,.05]),
                               trend=.2, spline=6, neighbors=11, bandwidth=.65, power=2., ridge=.1,
                               exact_radius=.95, exact_strength=.96, order=2, length=.7,
                               nugget=.12, kernel="matern32", broad_length=2., broad_weight=1., residual_weight=1.)
            actual = "sequence" if cls and name in {"gru","tcn","lnn"} and not ratio else view
            # CfC on augmented inputs uses one step per generated row.
            s = proposal(task,cfg,name,view=actual,ratio=ratio,method="local",**changes)
            yield s
    methods = METHODS + (("smote",) if cls else ())
    base = "logit" if cls else "lgbm"
    # Separate and combined generators, each dose with raw and physical controls.
    for ratio, view, method in itertools.product(RATIOS, ("raw","physical"), methods):
        yield proposal(task,cfg,base,view=view,ratio=ratio,method=method,trees=80,
                       scale="none" if not cls else "standard")
    if cls:
        for scale, view, take, c in itertools.product(("robust","standard","none"),
                ("raw","legacy","physical","nonlinear","poly","physics-only"),
                (None,[2],[2,3],[0,1,4],[0,1,2,3]), (.15, 2.7, 25, 140)):
            dim = 4 if view=="physics-only" else 5
            if take and max(take)>=dim:
                continue
            yield proposal(task,cfg,"logit",scale=scale,view=view,take=take,C=c)
        for w,n,view in itertools.product((2,4,8,16,30),("logit","xgb","cat","lgbm","tabm","residual","moe"),("temporal",)):
            for take in (None,[2,3,11,12,16,17,21,22,26,27]):
                yield proposal(task,cfg,n,view=view,window=w,take=take)
    else:
        for view in ("raw","physical","nonlinear","poly","physics-only"):
            for name in ("linear","lgbm","cat","xgb","additive","svm"):
                for take in (None,[0,1],[0,1,3],[0,1,2]):
                    yield proposal(task,cfg,name,view=view,take=take)


def perturb(task, s, rng):
    n = s["model"]
    q = dict(s)
    if n in {"local-linear","exact-vacuum","vacuum-kernel"}:
        q["metric"] = np.multiply(s["metric"], np.exp(rng.normal(0,.48,len(s["metric"])))).round(5).tolist()
        for key, items in {
            "neighbors":[4,6,8,12,16,24,36,60], "order":[1,2], "ridge":[.025,.06,.15,.4,1.],
            "bandwidth":[.25,.4,.65,.9,1.3], "power":[1,1.5,2,3,5], "spline":[0,4,7,10,15,22],
            "exact_radius":[.35,.6,1.,1.7,3.,6.], "exact_strength":[.7,.88,.97,1.],
            "length":[.18,.35,.65,1.,1.9], "nugget":[.008,.04,.13,.35,.7],
            "trend":[.01,.05,.2,1.0,4.], "residual_weight":[.85,.95,1,1.06]
        }.items():
            if rng.random()<.5:
                q[key] = rng.choice(items).item()
    if n in {"logit","additive","linear","svm","knn"}:
        q.update(C=float(np.exp(rng.uniform(-4,6))), alpha=float(np.exp(rng.uniform(-8,3))),
                 gamma=float(np.exp(rng.uniform(-5,1))), epsilon=float(np.exp(rng.uniform(-4,1))),
                 neighbors=int(rng.integers(3,45)), positive=float(np.exp(rng.uniform(-.7,1.25))),
                 scale=str(rng.choice(["standard","robust","none"])))
        if task=="occupancy" and n=="logit" and q["view"] not in {"temporal","sequence"}:
            q["loglight"] = bool(rng.integers(2))
        if n=="additive":
            q["spline"]=int(rng.choice([3,5,8,12,20]))
    if n in {"xgb","cat","lgbm","rf","extra","stack","ensemble","pgad"}:
        q.update(trees=int(rng.choice([64,128,256,500,800,1200])),
                 depth=int(rng.integers(2,12)), leaf=int(rng.integers(1,9)),
                 boost_lr=float(np.exp(rng.uniform(-4.2,-.9))))
    if device_for(dict(q, ratio=0))=="cuda":
        q.update(epochs=int(rng.choice([16,28,44,72,105])), width=int(rng.choice([16,32,64,96])),
                 lr=float(np.exp(rng.uniform(-7.9,-4.7))), dropout=float(rng.uniform(0,.30)),
                 decay=float(np.exp(rng.uniform(-11,-3.8))))
    if q["view"] in {"sequence","temporal"}:
        q["window"]=int(rng.choice([2,3,4,6,8,12,16,22,30]))
    if q.get("ratio") and n not in {"nca","knn","svm","skmlp","mlp","tabm","lnn","tcn","gru","embed","moe",
                                  "residual","rbf","kan","hybrid","local-linear","exact-vacuum","vacuum-kernel",
                                  "kernel-ridge","pgad","stack","ensemble"}:
        q["synthetic_weight"]=float(rng.choice([.1,.35,.65,1,1.5]))
    if n == "nca":
        q.update(temperature=float(np.exp(rng.uniform(-4,-.6))), neighbors=int(rng.integers(5,41)))
    return q
