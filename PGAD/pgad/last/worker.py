"""Fold execution using PGAD's own partition, stress, metrics and atomic checkpoints."""

import signal
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold, TimeSeriesSplit
from threadpoolctl import threadpool_limits

from ..config import load
from ..data import HOME, TARGET, folds, partition
from ..evaluate import metrics, score, stressed
from ..io import atomic, key
from .models import fit_model

SEEDS = (42, 137, 913)
ROOT = HOME / "runs/etapa4"
CFG = dict(workers=1, torch_threads=1, batch=256, vram_fraction=.62, epochs=24,
           trees=100, gen_epochs=30, diffusion_steps=24, loader_workers=0, seeds=list(SEEDS))
CONDITIONS = {"occupancy": ("prediction", "light_low", "light_high", "co2", "noise", "drift"),
              "ccpp": ("prediction", "noise", "drift")}
FRAMES = {}
SPLITS = {}
OPTIONS = {}


def init(device):
    import torch
    torch.set_num_threads(1)
    global LIMITER
    LIMITER = threadpool_limits(limits=1)
    OPTIONS.update(load("unrestricted", dict(CFG, device=device, vram_fraction=.40 if device=="cuda" else CFG["vram_fraction"])))
    for task in CONDITIONS:
        frame = partition(task, gap=OPTIONS["gap"])
        FRAMES[task] = frame
        SPLITS[task, "primary"] = list(folds(task, frame, 5, OPTIONS["gap"]))
        if task == "ccpp":
            SPLITS[task, "group"] = list(GroupKFold(5).split(frame, groups=frame.V))
        else:
            SPLITS[task, "alternate"] = list(TimeSeriesSplit(n_splits=4,gap=45).split(frame))


def dataset(task, condition, train, valid, seed):
    if condition == "prediction":
        return valid
    if condition in {"noise","drift"}:
        return stressed(task, valid, train, seed, condition, OPTIONS["stress_level"])
    frame = valid.copy()
    if condition == "light_low":
        frame["Light"] = np.maximum(0, frame.Light * .58 - 10)
    elif condition == "light_high":
        frame["Light"] = frame.Light * 1.30 + 25
    elif condition == "co2":
        frame["CO2"] = 410 + .65 * (frame.CO2 - 410)
        frame["Humidity"] = frame.Humidity + 2
    return frame


def threshold_grid(oofs):
    values = np.concatenate([p["prediction"] for p in oofs])
    return np.unique(np.r_[.5, np.linspace(.025,.975,39), np.quantile(values,np.linspace(.05,.995,75))])


def choose_cut(oofs):
    # For each scenario, count pointwise decisions at every observed/quantile cutoff.
    cuts = threshold_grid(oofs)
    quality = np.zeros(len(cuts))
    scenario_weights = (.50,.23,.10,.08,.045,.045)
    for condition, weight in zip(CONDITIONS["occupancy"], scenario_weights, strict=True):
        p = np.concatenate([f[condition] for f in oofs])
        y = np.concatenate([f["target"] for f in oofs])
        order = np.argsort(p)
        pos = np.r_[0, np.cumsum(y[order])]
        index = np.searchsorted(p[order], cuts, side="left")
        tp = pos[-1] - pos[index]
        f1 = 2*tp / np.maximum(1, pos[-1] + len(p) - index)
        quality += weight * f1
    best = np.flatnonzero(quality == quality.max())
    return float(cuts[best[np.argmin(abs(cuts[best]-.5))]])


def fold_directory(task, s, seed, protocol):
    name = key(dict(spec=s, seed=seed)) if protocol == "primary" else key(dict(spec=s, seed=seed, protocol=protocol))
    return ROOT / task / "folds" / name


def read_folds(task, s, seed, protocol):
    dest = fold_directory(task, s, seed, protocol)
    result = []
    for p in sorted(dest.glob("fold-*.npz")):
        with np.load(p) as f:
            result.append(dict(f))
    return result


def summarize(task, records):
    y = np.concatenate([r["target"] for r in records])
    pred = {name: np.concatenate([r[name] for r in records]) for name in CONDITIONS[task]}
    cut = choose_cut(records) if task=="occupancy" else .5
    results = {k: metrics(task, y, p, cut) for k,p in pred.items()}
    if task=="occupancy":
        # Calibrate the operating point on other folds before scoring each held fold.
        cuts = [choose_cut(records[:i]+records[i+1:]) if len(records)>1 else .5 for i in range(len(records))]
        matrix = {k: np.concatenate([r[k]>=c for r,c in zip(records,cuts,strict=True)]) for k in pred}
        valid = {k: metrics(task, y, values.astype(float), .5) for k,values in matrix.items()}
        quality = sum(weight * valid[k]["f1"] for k,weight in
                      zip(CONDITIONS[task],(.50,.23,.10,.08,.045,.045),strict=True))
        fixed = score(task, y, pred["prediction"])
        nominal = valid["prediction"]["f1"]
    else:
        quality = fixed = -results["prediction"]["rmse"]
        nominal = -quality
        valid = results
        cuts = [cut]*len(records)
    by_fold = []
    for index,(r, c) in enumerate(zip(records,cuts,strict=True)):
        by_fold.append(dict(fold=index,n=len(r["target"]),
            scores={k: metrics(task, r["target"], r[k], c) for k in CONDITIONS[task]}))
    return dict(score=float(quality), nominal=float(nominal), fixed=float(fixed),
                cut=cut, metrics=results, cross_calibrated=valid, folds=by_fold,
                seconds=sum(float(r["seconds"]) for r in records))


def fit_trial(task, s, seed, protocol="primary", prune=None):
    import warnings
    # Keep the aggregate log readable and never hide the exception for a failed fit.
    from sklearn.exceptions import ConvergenceWarning
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", category=UserWarning, module="lightgbm")
    frame = FRAMES[task]
    splits = SPLITS[task,protocol]
    dest = fold_directory(task,s,seed,protocol)
    records = []
    for i,(train_rows,val_rows) in enumerate(splits):
        path = dest / f"fold-{i}.npz"
        if path.exists():
            with np.load(path) as old:
                records.append(dict(old))
        else:
            start = time.monotonic()
            train, val = frame.iloc[train_rows],frame.iloc[val_rows]
            fit = fit_model(task,train,s,OPTIONS,seed+i)
            predictions = {k: fit.predict(dataset(task,k,train,val,seed+i)) for k in CONDITIONS[task]}
            if any(not np.isfinite(p).all() for p in predictions.values()):
                raise ValueError("Non-finite predictions")
            record = dict(position=val_rows,fold=np.full(len(val),i),target=val[TARGET[task]].to_numpy(),
                          seconds=time.monotonic()-start,**predictions)
            with atomic(path) as output:
                np.savez_compressed(output,**record)
            records.append(record)
        if prune is not None and i==2:
            trial = summarize(task,records)
            if trial["score"] < prune:
                return "pruned",trial
    return "complete",summarize(task,records)


def guarded(task, s, seed=42, protocol="primary", prune=None, timeout=1200):
    def expired(signum, frame):
        raise TimeoutError("Limite de tempo por trial")
    previous = signal.signal(signal.SIGALRM,expired)
    signal.setitimer(signal.ITIMER_REAL,timeout)
    try:
        state,result = fit_trial(task,s,seed,protocol,prune)
        return state,result,None
    except Exception as error:
        import traceback
        return "failed",None,f"{error}\n{traceback.format_exc(limit=7)}"
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        signal.signal(signal.SIGALRM,previous)


def mixture_trial(task,s,seed):
    components = [read_folds(task,m,seed,"primary") for m in s["members"]]
    if any(len(f)!=5 for f in components):
        return "failed",None,"Membro com OOF incompleto"
    destination = fold_directory(task,s,seed,"primary")
    records = []
    for i, parts in enumerate(zip(*components,strict=True)):
        first = parts[0]
        for r in parts[1:]:
            np.testing.assert_array_equal(first["position"],r["position"])
            np.testing.assert_array_equal(first["target"],r["target"])
        result = {k:first[k] for k in ("position","fold","target")}
        for name in CONDITIONS[task]:
            result[name] = np.column_stack([r[name] for r in parts]) @ s["weights"]
        result["seconds"]=sum(float(r["seconds"]) for r in parts)
        with atomic(destination/f"fold-{i}.npz") as output:
            np.savez_compressed(output,**result)
        records.append(result)
    return "complete",summarize(task,records),None
