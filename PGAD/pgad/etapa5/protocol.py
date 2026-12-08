"""Reuse PGAD folds and bundles under a nominal F1 selection rule."""

import json
import pickle
import signal
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from ..data import HOME
from ..io import atomic, key, save_json
from ..last import worker
from ..last.inference import SplineTrend
from ..last.models import Bundle, LinearDecision, augment_data, fit_model as existing_fit, matrix
from ..models import Model, WeightedCommittee

ROOT = HOME / "runs/etapa5a"
OLD = HOME / "runs/etapa4"
TZ = ZoneInfo("America/Sao_Paulo")
TRAIN_END = datetime(2026, 12, 6, 17, 5, tzinfo=TZ)
REPORT_END = datetime(2026, 12, 6, 17, 15, tzinfo=TZ)
CONFIRM_START = datetime(2026, 12, 6, 16, 50, tzinfo=TZ)
TASKS = ("occupancy", "ccpp")


def now():
    return datetime.now(TZ)


def read(file):
    return json.loads(file.read_text())


def model_id(spec):
    return key(spec)[:18]


def cache_dir(root, task, spec, seed=42, protocol="primary"):
    data = dict(spec=spec, seed=seed)
    if protocol != "primary":
        data["protocol"] = protocol
    return root / task / "folds" / key(data)


def locate(task, spec, seed=42, protocol="primary"):
    expected = 4 if protocol == "alternate" else 5
    for root in (ROOT, OLD):
        path = cache_dir(root, task, spec, seed, protocol)
        if all((path / f"fold-{i}.npz").exists() for i in range(expected)):
            return path
    return None


def records(path, fields=None):
    result = []
    for name in sorted(path.glob("fold-*.npz")):
        with np.load(name) as data:
            result.append({k: data[k] for k in (fields or data.files)})
    return result


def flatten(blocks, field="prediction"):
    return np.concatenate([row[field] for row in blocks])


def f1(y, decision):
    tp = np.count_nonzero(decision & y)
    return float(2*tp / max(1,np.count_nonzero(y)+np.count_nonzero(decision)))


def operating_cut(y, p):
    order = np.argsort(-p,kind="stable")
    y, p = y[order],p[order]
    boundaries=np.flatnonzero(np.r_[p[:-1]!=p[1:], True])
    quality=2*np.cumsum(y)[boundaries]/np.maximum(1,y.sum()+boundaries+1)
    peak=np.flatnonzero(quality >= quality.max()-1e-8)
    cuts=np.array([p[i] if i==len(p)-1 else p[i]+(p[i+1]-p[i])*.5 for i in boundaries[peak]])
    return float(cuts[np.argmin(abs(cuts-.5))])


def summary(task, blocks, fixed_cut=None):
    y=flatten(blocks,"target")
    p=flatten(blocks)
    if task=="ccpp":
        error=y-p
        return dict(score=-float(np.sqrt(np.mean(error**2))),mae=float(np.abs(error).mean()),
                    cut=.5,folds=[float(np.sqrt(np.mean((b["target"]-b["prediction"])**2))) for b in blocks])
    y=y.astype(bool)
    cut=operating_cut(y,p) if fixed_cut is None else fixed_cut
    cv=[]
    chronological=[]
    fixed=[]
    offset=0
    for block in blocks:
        end=offset+len(block["target"])
        other=np.r_[0:offset,end:len(y)]
        cross_cut=operating_cut(y[other],p[other]) if fixed_cut is None and y[other].any() else cut
        previous=operating_cut(y[:offset],p[:offset]) if fixed_cut is None and y[:offset].any() else .5
        if fixed_cut is not None:
            previous=fixed_cut
        cv.append(np.asarray(block["prediction"],dtype=float)>=cross_cut)
        chronological.append(np.asarray(block["prediction"],dtype=float)>=previous)
        fixed.append(dict(n=len(block["target"]),positives=int(np.count_nonzero(block["target"])),
                          f1=f1(y[offset:end],cv[-1]),cut=float(cross_cut)))
        offset=end
    decision=np.concatenate(cv)
    nominal=f1(y,decision)
    chrono=f1(y,np.concatenate(chronological))
    mask=np.arange(len(y))>=sum(len(x["target"]) for x in blocks[:-2])
    recent=f1(y[mask],decision[mask])
    scenarios={}
    for cond in ("light_low","light_high","co2","noise","drift"):
        if cond in blocks[0]:
            scenarios[cond]=f1(y,flatten(blocks,cond)>=cut)
    return dict(score=nominal,cut=cut,nominal_f1=nominal,prequential_f1=chrono,recent_f1=recent,
                f1_at_05=f1(y,p>=.5),f1_calibration=f1(y,p>=cut),
                fp=int(np.count_nonzero(decision & ~y)),fn=int(np.count_nonzero(~decision & y)),
                stress=scenarios,folds=fixed)


def link_cache(task,spec,seed,protocol,available):
    target=cache_dir(ROOT,task,spec,seed,protocol)
    if target!=available and not target.exists():
        target.parent.mkdir(parents=True,exist_ok=True)
        target.symlink_to(available,target_is_directory=True)


@dataclass
class SharedPrediction:
    """Compute identical sensor features and scaling once for a mixture."""

    task: str
    spec: dict
    members: list
    weights: np.ndarray
    threshold: float

    def predict(self, frame, last_only=False):
        reference=self.members[0]
        x=matrix(self.task,frame,reference.spec,last_only)
        if reference.center is not None:
            x=(x-reference.center)/reference.scale
        return np.column_stack([m.predictor.predict(x) for m in self.members]) @ self.weights

    def decide(self, frame, last_only=False):
        return self.predict(frame,last_only)>=self.threshold


def optimized(model,task,dev):
    changed=deepcopy(model)
    if task=="occupancy":
        if isinstance(changed,WeightedCommittee):
            take=np.flatnonzero(changed.weights)
            if len(take)==1 and changed.weights[take[0]]==1:
                chosen=changed.members[take[0]]
                chosen.threshold=changed.threshold
                changed=chosen
        if isinstance(changed,Model) and changed.spec["model"]=="cat":
            changed=Bundle(task,changed.spec,changed.model,changed.scaler.mean_,changed.scaler.scale_,changed.threshold)
    else:
        from ..advanced.models import ResidualLocal
        members=changed.members if isinstance(changed,WeightedCommittee) else [changed]
        for member in members:
            p=getattr(member,"predictor",getattr(member,"model",None))
            if isinstance(p,ResidualLocal) and hasattr(p.trend,"steps"):
                p.trend=SplineTrend.from_pipeline(p.trend)
        if isinstance(changed,WeightedCommittee) and all(isinstance(m,Bundle) for m in members):
            first=members[0]
            same=all(m.spec["view"]==first.spec["view"]=="raw" and
                     not m.spec.get("take") and not m.spec.get("loglight") and
                     np.array_equal(first.center,m.center) and np.array_equal(first.scale,m.scale)
                     for m in members)
            if same:
                changed=SharedPrediction(task,first.spec,members,changed.weights,changed.threshold)
    # Parity uses development data. The sealed originals never change.
    reference=model.predict(dev)
    made=changed.predict(dev)
    error=float(np.max(np.abs(reference-made)))
    if not np.allclose(reference,made,rtol=1e-12,atol=1e-12):
        return model,None
    if task=="occupancy" and not np.array_equal(model.decide(dev),changed.decide(dev)):
        return model,None
    return changed,error


def fit_model(task,spec_frame,spec,cfg,seed):
    if spec["model"]=="mix":
        members=[fit_model(task,spec_frame,s,cfg,seed) for s in spec["members"]]
        return WeightedCommittee(task,members,weights=np.asarray(spec["weights"]))
    if spec["model"]!="logit" or "penalty_type" not in spec:
        return existing_fit(task,spec_frame,spec,cfg,seed)
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import RobustScaler,StandardScaler
    from ..data import TARGET

    augmented=augment_data(task,spec_frame,spec,cfg,seed)
    x=matrix(task,augmented,spec)
    kind=spec["scale"]
    classes=spec.get("class_weight",{0:1,1:spec["positive"]})
    center=scale=None
    if kind!="none":
        normalizer=(StandardScaler() if kind=="standard" else RobustScaler()).fit(x)
        center,scale=(normalizer.mean_ if kind=="standard" else normalizer.center_),normalizer.scale_
        x=(x-center)/scale
    weights=None
    if spec.get("ratio") and spec.get("synthetic_weight",1)!=1:
        weights=np.ones(len(x))
        weights[len(spec_frame):]=spec["synthetic_weight"]
    penalty=spec["penalty_type"]
    solver="saga" if penalty=="elasticnet" else "liblinear"
    args={"l1_ratio":spec.get("l1_ratio",.5)} if penalty=="elasticnet" else {}
    fitted=LogisticRegression(C=spec["C"],penalty=penalty,solver=solver,max_iter=350,
                              class_weight=classes,random_state=seed,**args)
    fitted.fit(x,augmented[TARGET[task]].to_numpy(),sample_weight=weights)
    coef=fitted.coef_[0]
    offset=float(fitted.intercept_[0])
    if center is not None:
        coef=coef/scale
        offset-=float(center@coef)
    return Bundle(task,spec,LinearDecision(coef,offset))


def initialize(device):
    worker.ROOT=ROOT
    worker.fit_model=fit_model
    worker.init(device)


def train(task, spec, seed, protocol, timeout):
    if now()>=TRAIN_END:
        return "deferred",None,"corte de treino"
    cached=locate(task,spec,seed,protocol)
    if cached:
        link_cache(task,spec,seed,protocol,cached)
        return "complete",summary(task,records(cached)),None
    state,_,error=worker.guarded(task,spec,seed,protocol,timeout=timeout)
    if state=="complete":
        return state,summary(task,records(cache_dir(ROOT,task,spec,seed,protocol))),None
    return state,None,error


def package(task, spec, source, summary_item, timeout):
    out=ROOT/"bundles"/task/model_id(spec)
    if out.with_suffix(".json").exists():
        return "complete",read(out.with_suffix(".json")),None
    def expired(_signum,_frame):
        raise TimeoutError("prazo do bundle")
    previous=signal.signal(signal.SIGALRM,expired)
    signal.setitimer(signal.ITIMER_REAL,timeout)
    try:
        frame=worker.FRAMES[task]
        if source:
            with Path(source).open("rb") as stream:
                native=pickle.load(stream)
        else:
            if now()>=TRAIN_END:
                return "deferred",None,"corte de treino"
            native=fit_model(task,frame,spec,worker.OPTIONS,42)
        native.threshold=summary_item["cut"]
        bundle,error=optimized(native,task,frame)
        with atomic(out.with_suffix(".pkl")) as output:
            pickle.dump(bundle,output,protocol=5)
        value=dict(path=str(out.with_suffix(".pkl").relative_to(HOME)),parity=error,
                   original_class=type(native).__name__,bundle_class=type(bundle).__name__,
                   threshold=bundle.threshold,source=source,finished=now().isoformat())
        save_json(out.with_suffix(".json"),value)
        return "complete",value,None
    except Exception as exc:
        return "failed",None,repr(exc)
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        signal.signal(signal.SIGALRM,previous)
