"""Short experiments centered on sensor experts and promising local regressors."""

from collections import Counter, defaultdict
from itertools import product
import json

import numpy as np

from ..last import plans as previous
from ..last.models import device_for
from .protocol import OLD, read

CFG=dict(windows=[4,8,16,30],trees=100,epochs=24,teachers=["xgb+cat","extra+lgbm"])


def proposal(task,name,**kwargs):
    return previous.proposal(task,CFG,name,**kwargs)


def occupancy():
    rs=np.random.default_rng(6504)
    sensor_masks=(None,[2],[3],[0,1,4],[2,3],[0,1,2,3],[0,2],[1,2,3],
                  [0,3,4],[0,2,3,4])
    # Paired real controls across the same features, scales and regularization.
    for i,(view,take,c,scale) in enumerate(product(("raw","legacy","physical","nonlinear"),
            sensor_masks,(.025,.16,1,2.72255,15,80),("standard","robust","none"))):
        yield proposal("occupancy","logit",view=view,take=take,C=c,scale=scale),i
    priority=720
    for i,(view,c,window) in enumerate(product(("raw","physical","temporal"),(.12,1,8,60),(4,8,16,30))):
        for n in ("logit","additive","lgbm","knn"):
            q=proposal("occupancy",n,view=view,C=c,window=window,spline=6,trees=96,depth=3)
            yield q,priority+i
    for i,(method,view,ratio,c) in enumerate(product(("local","mixup","noise","light-domain","physics","copula"),
            ("raw","physical","legacy"),(.1,.25,.5,1),(.25,2.72,12))):
        yield proposal("occupancy","logit",method=method,view=view,ratio=ratio,C=c,scale="standard"),900+i
    for i in range(1450):
        view=str(rs.choice(("raw","legacy","physical","nonlinear","poly","temporal"),
                           p=[.18,.19,.25,.12,.10,.16]))
        model=str(rs.choice(("logit","additive","lgbm","xgb","knn","cat"),p=[.57,.18,.08,.06,.07,.04]))
        take=sensor_masks[int(rs.integers(len(sensor_masks)))]
        if view=="temporal" and rs.random()<.45:
            take=[2,3,11,12,16,17,21,22,26,27]
        s=proposal("occupancy",model,view=view,take=take,
            scale=str(rs.choice(("standard","robust","none"),p=[.55,.32,.13])),
            C=float(np.exp(rs.uniform(-5,5))),window=int(rs.choice([2,4,6,8,12,18,30])),
            neighbors=int(rs.integers(5,35)),positive=float(np.exp(rs.uniform(-.75,1.1))),
            spline=int(rs.choice([3,4,6,8,12])),trees=int(rs.choice([40,64,96,144,240])),
            boost_lr=float(rs.choice([.04,.075,.12,.18])),depth=int(rs.integers(2,7)))
        if model=="logit":
            penalty=str(rs.choice(("l1","l2","elasticnet"),p=[.30,.63,.07]))
            s.update(penalty_type=penalty)
            if rs.random()<.32:
                s["class_weight"]="balanced"
            if view!="temporal":
                s["loglight"]=bool(rs.integers(2))
        yield s,1060+i
    for i,(name,view,w,width) in enumerate(product(("embed","residual","tabm","tcn","gru","nca"),
            ("raw","physical"),(4,12),(16,32,64))):
        actual="sequence" if name in {"tcn","gru"} else view
        if actual=="sequence" and view!="raw":
            continue
        yield proposal("occupancy",name,view=actual,window=w,width=width,
                       epochs=22,neighbors=12),200+i


def ccpp():
    top=read(OLD/"ccpp/selection.json")["finalists"]
    source=[]
    for row in top.values():
        if row["score_mean"] < -2.75:
            continue
        s=row["spec"]
        source.extend(s.get("members",[s]))
    source=[s for s in source if s["model"] in {"vacuum-kernel","exact-vacuum","local-linear"}]
    rs=np.random.default_rng(6505)
    for i in range(1750):
        base=source[i%len(source)]
        if i < 60:
            q=previous.perturb("ccpp",base,rs)
        else:
            q=dict(base,metric=np.multiply(base["metric"],np.exp(rs.normal(0,.19,4))).round(6).tolist())
            params={
                "neighbors":[4,6,8,10,12,16,20,28],"bandwidth":[.35,.55,.65,.8,1.15],
                "power":[1,1.5,2,2.5,3.5],"ridge":[.025,.045,.08,.13,.25,.45],
                "trend":[.1,.35,.75,1.5,3.,5.],"spline":[4,5,6,7,8,10,12],
                "residual_weight":[.87,.93,.98,1,1.035],"order":[1,2],
                "length":[.28,.43,.55,.65,.8,1.02,1.35],"nugget":[.03,.07,.13,.22,.3,.45,.65],
                "exact_strength":[.62,.72,.8,.88,.95,1.],"exact_radius":[.7,1.1,1.6,2.3,3.2,5.],
            }
            for k,v in params.items():
                if rs.random()<.29:
                    q[k]=rs.choice(v).item()
        if i%33==1:
            q.update(ratio=.25,method="local")
        yield q,i
    for i,(name,view,width) in enumerate(product(("nca","embed","tabm","hybrid","residual"),
            ("raw","physical"),(16,32,64))):
        if name=="hybrid" and view!="physical":
            continue
        yield proposal("ccpp",name,view=view,width=width,epochs=22,neighbors=16),200+i


def deferred(db,task):
    rows=db.execute("""SELECT spec,priority FROM trials WHERE task=? AND state='deferred'
                        AND device='cuda' ORDER BY priority""",(task,)).fetchall()
    seen=Counter()
    candidates=[]
    for row in rows:
        spec=json.loads(row[0]); ratio=spec.get("ratio",0)
        name=spec["model"]
        if ratio>1 or spec.get("epochs",24)>72 or (ratio and spec.get("trees",100)>600):
            continue
        if task=="occupancy":
            order=("logit","additive","knn","cat","embed","residual","lgbm","xgb","tcn","nca","moe","gru","tabm")
        else:
            order=("nca","cat","lgbm","xgb","embed","residual","tabm","additive","hybrid")
        if name not in order:
            continue
        rank=10*seen[name]+order.index(name)+(ratio>.25)*6
        if seen[name]<13:
            candidates.append((rank,row[1],spec))
            seen[name]+=1
    chosen=sorted(candidates,key=lambda r:r[:2])[:(84 if task=="occupancy" else 34)]
    for i,(_,priority,spec) in enumerate(chosen):
        yield spec,i*2
