"""Run short, bounded CPU/CUDA batches and reuse Stage 4 OOF predictions."""

import argparse
import csv
import itertools
import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from multiprocessing import get_context

import numpy as np
import psutil
from filelock import FileLock

from ..data import HOME
from ..io import atomic, key, save_json
from ..last.models import device_for
from ..last.queue import Queue
from ..last.run import resources, stop_executor
from . import plans, protocol as p

ROOT=p.ROOT
STOP=False


def old_db():
    return sqlite3.connect(f"file:{p.OLD/'queue.sqlite'}?mode=ro",uri=True)


def stored_models(task):
    run=p.OLD/task
    board=p.read(run/"leaderboard.json")
    result={}
    for row in board:
        label=row["family"]
        record=p.read(run/"confirmation"/f"{label}.json")
        spec=record["variants"][record["selected"]]["spec"]
        result[p.model_id(spec)]=str(run/"models"/f"{label}.pkl")
    return result


def rank_value(task,s):
    if task=="ccpp":
        return s["score"]
    return .85*s["nominal_f1"]+.15*min(s["nominal_f1"],s["prequential_f1"])


def archive_one(args):
    task,raw,phase,old_score=args
    spec=json.loads(raw)
    path=p.locate(task,spec)
    if path is None:
        return None
    result=p.summary(task,p.records(path,("target","prediction"))) if task=="occupancy" else dict(score=old_score)
    return dict(id=p.model_id(spec),spec=spec,origin="etapa4/"+phase,metrics=result,
                ranking=rank_value(task,result))


def archive():
    with old_db() as db:
        for task in p.TASKS:
            indexed=[]
            args=[(task,s,phase,value) for s,phase,value in db.execute(
                "SELECT spec,phase,score FROM trials WHERE task=? AND state='complete' AND seed=42 AND protocol='primary'",(task,))]
            with ProcessPoolExecutor(max_workers=5,mp_context=get_context("spawn")) as workers:
                for row in workers.map(archive_one,args,chunksize=25):
                    if row:
                        indexed.append(row)
            indexed.sort(key=lambda x:(-x["ranking"],x["id"]))
            save_json(ROOT/f"archive-{task}.json",indexed)
            print(f"Cache {task}, {len(indexed)}/{len(args)} OOF indexados",flush=True)


def merge(queue,task):
    archived=ROOT/f"archive-{task}.json"
    known={s["id"]:s for s in p.read(archived)} if archived.exists() else {}
    for row in queue.db.execute("SELECT * FROM trials WHERE task=? AND state='complete' AND seed=42 AND protocol='primary'",(task,)):
        s=json.loads(row["spec"])
        m=json.loads(row["result"])
        name=p.model_id(s)
        known[name]=dict(id=name,spec=s,metrics=m,ranking=rank_value(task,m),origin=row["phase"])
    return sorted(known.values(),key=lambda r:(-r["ranking"],r["id"]))


def report_status(queue,phase,active,started):
    state=dict(at=p.now().isoformat(),phase=phase,active=active,started=started,
               cutoff=p.TRAIN_END.isoformat(),deadline=p.REPORT_END.isoformat(),
               counts=queue.counts(),resources=resources())
    save_json(ROOT/"status.json",state)


def queue_initial(q):
    if q.stage("initial"):
        return
    with old_db() as old:
        for task,fn in [("occupancy",plans.occupancy),("ccpp",plans.ccpp)]:
            for spec,priority in fn():
                if not p.locate(task,spec):
                    q.add(task,"A",spec,3*priority+(task=="ccpp"))
            for spec,priority in plans.deferred(old,task):
                if not p.locate(task,spec):
                    q.add(task,"A",spec,priority+(task=="ccpp"))
    q.stage("initial","done")


def family(row):
    spec=row["spec"]
    if spec["model"]=="archive":
        return "archive-"+spec["family"]
    return spec["model"]


def spread(rows,number=2):
    families=defaultdict(list)
    for row in rows:
        if len(families[family(row)])<number:
            families[family(row)].append(row)
    return [r for group in families.values() for r in group]


def refine(queue,round_no):
    rng=np.random.default_rng(5442+round_no)
    for task in p.TASKS:
        prior=merge(queue,task)
        kinds={"logit","additive","lgbm","knn","cat","xgb"} if task=="occupancy" else {"vacuum-kernel","local-linear","exact-vacuum"}
        rest=[r for r in prior if family(r) in kinds and device_for(r["spec"])=="cpu"]
        if not rest:
            continue
        selected=list({r["id"]:r["spec"] for r in [*rest[:22],*spread(rest,2)[:12]]}.values())
        for i in range(400):
            s=plans.previous.perturb(task,selected[i%len(selected)],rng)
            if task=="occupancy" and s["model"]=="logit":
                s.update(penalty_type=str(rng.choice(["l1","l2","l2"])),
                         class_weight="balanced" if rng.random()<.2 else None)
                if s["class_weight"] is None:
                    s.pop("class_weight")
            q= 2600+round_no*500+i
            if not p.locate(task,s):
                queue.add(task,"A",s,q+(task=="ccpp"))
    queue.db.commit()


def execute_job(row,seconds):
    return p.train(row["task"],json.loads(row["spec"]),row["seed"],row["protocol"],seconds)


def make_pools():
    n=min(14,max(2,len(os.sched_getaffinity(0))-4),max(2,int((psutil.virtual_memory().available/2**30-4)/.95)))
    gpu=2 if resources().get("vram_total_mib",0)>=7600 else 1 if "vram_mib" in resources() else 0
    limits={"cpu":n}
    if gpu:
        limits["cuda"]=gpu
    pools={k:ProcessPoolExecutor(max_workers=count,mp_context=get_context("spawn"),
                                 initializer=p.initialize,initargs=(k,)) for k,count in limits.items()}
    return pools,limits


def train_loop(queue,phase,until,started,extra=None):
    pools,limits=make_pools()
    active={}
    last=0
    rounds=0
    try:
        while not STOP and p.now()<until:
            if time.monotonic()-last>=25:
                report_status(queue,phase,len(active),started)
                hw=resources()
                last=time.monotonic()
            if extra and p.now()<until and extra(queue,active):
                queue.db.commit()
            if phase=="A" and rounds<8 and (until-p.now()).total_seconds()>130:
                pending_cpu=queue.db.execute("SELECT count(*) FROM trials WHERE state='pending' AND phase='A' AND device='cpu'").fetchone()[0]
                if pending_cpu<30 and queue.counts("A").get("complete",0)>120:
                    rounds+=1
                    refine(queue,rounds)
            for lane,pool in pools.items():
                if hw["ram_free_gib"]<3 or hw["disk_free_gib"]<2 or hw.get("cpu_temp_c",0)>91:
                    continue
                if lane=="cuda" and (hw.get("gpu_temp_c",0)>83 or hw.get("vram_mib",0)>7100):
                    continue
                busy=sum(lane==job[0] for job in active.values())
                for _ in range(limits[lane]-busy):
                    remaining=(until-p.now()).total_seconds()
                    if remaining < (55 if lane=="cuda" else 12):
                        break
                    row=queue.pop(phase,lane)
                    if row is None:
                        break
                    max_s=min(260 if phase=="A" else 340,int(remaining-3))
                    job=pool.submit(execute_job,dict(row),max_s)
                    active[job]=(lane,row,time.monotonic(),None)
            done,_=wait(tuple(active),timeout=2,return_when=FIRST_COMPLETED) if active else ([],[])
            for future in done:
                lane,row,begin,callback=active.pop(future)
                try:
                    state,result,error=future.result()
                except Exception as ex:
                    state,result,error="failed",None,repr(ex)
                if row is not None:
                    queue.finish(row,state,result,error,time.monotonic()-begin)
                elif error:
                    with (ROOT/"bundle-errors.log").open("a") as log:
                        log.write(f"{callback}: {error}\n")
            if extra:
                extra.submit(pools,limits,active,until)
            if not active:
                if not queue.counts(phase).get("pending",0):
                    return
                if (until-p.now()).total_seconds()<60:
                    break
                time.sleep(2)
    finally:
        for executor in pools.values():
            stop_executor(executor)
        queue.db.execute("UPDATE trials SET state='pending' WHERE state='running'")
        queue.db.commit()
        if not STOP:
            queue.expire(phase,"corte da fase")
        report_status(queue,phase,0,started)


def blend_blocks(task,blocks,weights):
    out=[]
    for parts in zip(*blocks,strict=True):
        for k in ("position","target"):
            if not all(np.array_equal(parts[0][k],q[k]) for q in parts[1:]):
                raise ValueError("Fold membership differs")
        row={k:parts[0][k] for k in ("position","fold","target")}
        row["seconds"]=0
        for cond in p.worker.CONDITIONS[task]:
            row[cond]=np.column_stack([a[cond] for a in parts]) @ weights
        out.append(row)
    return out


def mixture_search(queue,task,ranking):
    rows=[r for r in ranking if r["spec"]["model"] not in {"mix","calibrated"}]
    pool=[*rows[:14],*spread(rows,1)[:13]]
    pool=list({r["id"]:r for r in pool}.values())
    cached={r["id"]:p.records(path) for r in pool if (path:=p.locate(task,r["spec"]))}
    pool=[r for r in pool if r["id"] in cached]
    candidates=[]
    for a,b in itertools.combinations(pool,2):
        if STOP or p.now()>=p.TRAIN_END:
            break
        choices=[a["spec"],b["spec"]]
        view="temporal" if any(s["view"] in {"temporal","sequence"} for s in choices) else "raw"
        weights=(.15,.35,.5,.65,.85)
        if task=="ccpp":
            pa=p.flatten(cached[a["id"]])
            pb=p.flatten(cached[b["id"]])
            y=p.flatten(cached[a["id"]],"target")
            delta=pa-pb
            energy=float(delta@delta)
            if energy>0:
                optimum=float(np.clip((y-pb)@delta/energy,.05,.95))
                weights=(*weights,round(optimum,6))
        for w in weights:
            spec=dict(model="mix",view=view,ratio=0,method="local",window=max(s.get("window",1) for s in choices),
                      weights=[w,1-w],members=choices)
            blocks=blend_blocks(task,[cached[a["id"]],cached[b["id"]]],spec["weights"])
            result=p.summary(task,blocks)
            candidates.append((rank_value(task,result),spec,result))
    candidates.sort(key=lambda x:-x[0])
    save_json(ROOT/f"ensembles-{task}.json",[
        dict(id=p.model_id(s),spec=s,ranking=r,metrics=m) for r,s,m in candidates
    ])
    for r,s,m in candidates[:14]:
        rowid=queue.add(task,"D",s,0)
        row=queue.by_id(rowid)
        directory=p.cache_dir(ROOT,task,s)
        ids=[p.model_id(m) for m in s["members"]]
        blocks=blend_blocks(task,[cached[i] for i in ids],s["weights"])
        for i,block in enumerate(blocks):
            with atomic(directory/f"fold-{i}.npz") as dump:
                np.savez_compressed(dump,**block)
        queue.finish(row,"complete",m,None,0)
    return len(candidates)


class Packages:
    def __init__(self,tasks):
        self.tasks=tasks
        self.scheduled=set()

    def __call__(self,queue,active):
        return False

    def submit(self,pools,limits,active,until):
        if (until-p.now()).total_seconds()<25:
            return
        for task,spec,metrics,source in self.tasks:
            identifier=(task,p.model_id(spec))
            if identifier in self.scheduled:
                continue
            lane="cpu" if source else device_for(spec)
            if lane not in pools:
                continue
            busy=sum(lane==j[0] for j in active.values())
            if busy>=limits[lane]:
                continue
            self.scheduled.add(identifier)
            job=pools[lane].submit(p.package,task,spec,source,metrics,min(260,int((until-p.now()).total_seconds()-3)))
            active[job]=(lane,None,time.monotonic(),identifier)


def incumbent_row(task):
    choice=p.read(p.OLD/"decisao.json")["tasks"][task]
    label=choice["frozen"]["family"]
    r=p.read(p.OLD/task/"confirmation"/f"{label}.json")
    spec=r["variants"][r["selected"]]["spec"]
    return spec,choice["frozen"]["threshold"]


def confirm(queue,started):
    work=[]
    ready={}
    archived=ROOT/"shortlist.json"
    fixed=p.read(archived) if archived.exists() else {}
    for task in p.TASKS:
        raw=merge(queue,task)
        lead=incumbent_row(task)
        src=stored_models(task)
        archive_refs=[x for x in raw if x["id"] in src]
        group=[*raw[:5], *spread(raw,1)[:(9 if task=="occupancy" else 5)],
               *archive_refs[:5]]
        if task=="occupancy":
            for name in ("logit","additive"):
                specialists=[r for r in raw if r["spec"]["model"]==name]
                if specialists:
                    group.append(specialists[0])
                alternate=next((r for r in specialists[1:] if r["spec"]["view"]!=specialists[0]["spec"]["view"]),None) if specialists else None
                if alternate:
                    group.append(alternate)
        anchor=next((x for x in raw if x["spec"]==lead[0]),None)
        hist=[r for r in raw if r["spec"]["model"]=="legacy-LogisticRegression"][:1]
        if anchor:
            group += [anchor]
        group+=hist
        group=fixed.get(task) or list({r["id"]:r for r in group}.values())
        ready[task]=group
        for i,r in enumerate(group):
            spec=r["spec"]
            cut=r["metrics"].get("cut")
            if cut is None:
                cached=p.locate(task,spec)
                if cached:
                    r["metrics"]=p.summary(task,p.records(cached))
            if task=="ccpp":
                protocol="group"
            else:
                protocol="alternate"
            if not p.locate(task,spec,42,protocol):
                queue.add(task,"F",spec,i*5,42,protocol)
            for j,seed in enumerate(p.worker.SEEDS[1:]):
                if not p.locate(task,spec,seed):
                    queue.add(task,"F",spec,i*5+j+1,seed)
            work.append((task,spec,r["metrics"],src.get(r["id"])))
    queue.db.commit()
    save_json(ROOT/"shortlist.json",ready)
    # Save ready-to-deploy estimators early, before the hard training cutoff.
    bundles=Packages(work)
    if p.now()<p.TRAIN_END:
        # A queue with no new folds can still contain models awaiting a bundle.
        from datetime import timedelta
        train_loop(queue,"F",p.TRAIN_END-timedelta(seconds=6),started,bundles)


def main():
    global STOP
    def halt(*_):
        global STOP
        STOP=True
    signal.signal(signal.SIGTERM,halt)
    signal.signal(signal.SIGINT,halt)
    ROOT.mkdir(parents=True,exist_ok=True)
    with FileLock(str(ROOT/"writer.lock"),timeout=0):
        (ROOT/"pid").write_text(str(os.getpid()))
        started=p.now().isoformat()
        queue=Queue(ROOT/"queue.sqlite")
        report_status(queue,"preflight",0,started)
        if not (ROOT/"archive-ccpp.json").exists():
            index=subprocess.Popen([sys.executable,"-m","pgad.etapa5.search","archive"],cwd=HOME)
        else:
            index=None
        if p.now()<p.CONFIRM_START and not (ROOT/"shortlist.json").exists():
            queue_initial(queue)
            print(f"{p.now().isoformat()} treino inicial {queue.counts()}",flush=True)
            train_loop(queue,"A",p.CONFIRM_START,started)
        if STOP:
            return
        if index is not None and index.poll() is None:
            try:
                index.wait(timeout=25)
            except subprocess.TimeoutExpired:
                index.terminate()
        if p.now()<p.TRAIN_END and not (ROOT/"decisao-validacao.json").exists():
            if not (ROOT/"shortlist.json").exists():
                for task in p.TASKS:
                    count=mixture_search(queue,task,merge(queue,task))
                    print(task,count,"ensembles OOF",flush=True)
            confirm(queue,started)
        if STOP:
            return
        report_status(queue,"consolidation",0,started)
        from .release import consolidate
        consolidate(queue)
        report_status(queue,"complete",0,started)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["run","archive","consolidate"])
    mode=parser.parse_args().mode
    if mode=="archive":
        archive()
    elif mode=="consolidate":
        from .release import consolidate
        with FileLock(str(ROOT/"writer.lock"),timeout=0):
            consolidate(Queue(ROOT/"queue.sqlite"))
    else:
        main()
        if STOP:
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0)
