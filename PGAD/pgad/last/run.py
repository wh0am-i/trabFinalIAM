"""Run the last PGAD search autonomously with durable folds and a local deadline."""

import argparse
import itertools
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import psutil
from filelock import FileLock

from ..data import HOME
from ..io import key, save_json
from . import plans, worker
from .queue import Queue

ROOT = worker.ROOT
TZ = ZoneInfo("America/Sao_Paulo")
DB = ROOT / "queue.sqlite"
SEEDS = worker.SEEDS
PHASES = ("A","B","C","D","E","F")
TITLES = {"A":"Cobertura", "B":"Busca aprofundada", "C":"Refinamento", "D":"Ensembles OOF",
          "E":"Inferência", "F":"Confirmação", "entrega":"Materiais", "concluido":"Concluído"}
STOP = False


def local():
    return datetime.now(TZ)


def settings(args):
    deadline = datetime.fromisoformat(args.until)
    if not deadline.tzinfo:
        deadline = deadline.replace(tzinfo=TZ)
    return deadline


def resources():
    ram = psutil.virtual_memory()
    measured = dict(cpu_percent=psutil.cpu_percent(), ram_gib=round(ram.used/2**30,2),
                    ram_total_gib=round(ram.total/2**30,2),
                    ram_free_gib=round(ram.available/2**30,2),
                    disk_free_gib=round(psutil.disk_usage(HOME).free/2**30,2))
    try:
        cmd = ["nvidia-smi","--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
               "--format=csv,noheader,nounits"]
        line = subprocess.check_output(cmd,timeout=4,text=True).splitlines()[0]
        measured.update(zip(("gpu_percent","vram_mib","vram_total_mib","gpu_temp_c"),
                            map(int,line.split(",")),strict=True))
    except (OSError,subprocess.SubprocessError,IndexError,ValueError):
        pass
    try:
        entries=[i.current for values in psutil.sensors_temperatures().values() for i in values]
        if entries:
            measured["cpu_temp_c"]=max(entries)
    except (AttributeError,OSError):
        pass
    return measured


def identity(row):
    return json.loads(row["spec"])


def group(spec):
    if spec["model"]=="archive":
        return spec["family"]
    return spec["model"]


def by_family(rows, count=2):
    family = defaultdict(list)
    for row in rows:
        family[group(identity(row))].append(row)
    return [row for values in family.values() for row in values[:count]]


def enqueue(queue,phase):
    if queue.stage(phase):
        return
    cfg = dict(windows=[4,8,16,30],trees=worker.CFG["trees"],epochs=worker.CFG["epochs"],
               teachers=["xgb+cat","extra+lgbm"])
    for ti,task in enumerate(plans.TASKS):
        rng = np.random.default_rng(6063+17*ti+PHASES.index(phase))
        prior = queue.candidates(task)
        if phase == "A":
            for i,s in enumerate(plans.cover(task,cfg)):
                queue.add(task,phase,s,2*i+ti)
        elif phase in {"B","C"} and prior:
            candidates = [r for r in prior if group(identity(r)) not in {"mix","archive"} and
                          identity(r)["model"] not in {"archive","legacy-LogisticRegression","kernel-ridge"}]
            eligible = by_family(candidates,2 if phase=="B" else 3)
            models = [identity(r) for r in eligible]
            if task=="ccpp":
                models += [plans.local_base(task,cfg,model=n) for n in ("exact-vacuum","vacuum-kernel","local-linear")]
            if not models:
                continue
            # Promote a spread of families before allocating more trials near the best.
            order = list(range(len(models)))
            for i in range(4000 if phase=="B" else 2600):
                if i < len(models)*9:
                    j=order[i%len(order)]
                else:
                    eligible_ids = np.arange(len(models))
                    weights = np.exp(-eligible_ids / max(3,len(models)/4))
                    j=int(rng.choice(eligible_ids,p=weights/weights.sum()))
                base = models[j]
                s = plans.perturb(task,base,rng)
                if phase=="C" and s["view"] not in {"sequence","temporal"} and s["model"] not in {"vacuum-kernel","exact-vacuum","local-linear","pgad","stack","ensemble"}:
                    s["ratio"]=float(rng.choice([0,.025,.05,.1,.25,.5,1,2,5,10]))
                    s["method"]=str(rng.choice(plans.METHODS+(("smote",) if task=="occupancy" else ())))
                    if s["model"] in {"svm","knn","skmlp","nca"}:
                        s.pop("synthetic_weight",None)
                        s["ratio"]=min(s["ratio"],1)
                queue.add(task,phase,s,2*i+ti)
        elif phase == "D" and prior:
            candidates = [identity(r) for r in prior if identity(r)["model"] not in {"mix","calibrated"}]
            spread = [identity(r) for r in by_family(prior,1)[:10]]
            members = list({key(s):s for s in [*candidates[:14],*spread]}.values())
            pairs=list(itertools.combinations(members,2))
            i=0
            for (a,b),w in itertools.product(pairs,(.15,.30,.5,.7,.85)):
                if key(a)==key(b):
                    continue
                s = mix(a,b,w)
                queue.add(task,phase,s,2*i+ti)
                i+=1
            # A few triple averages are fixed OOF proposals, independently confirmed later.
            for triple in itertools.combinations(members[:10],3):
                queue.add(task,phase,dict(model="mix",view=mixture_view(triple),ratio=0,method="local",
                                       window=max(x.get("window",1) for x in triple),
                                       members=list(triple),weights=[.5,.3,.2]),2*i+ti)
                i+=1
        elif phase == "E" and prior:
            shortlist = [identity(r) for r in prior if identity(r)["model"] in {"logit","cat","xgb","lgbm","tabm","pgad"}]
            count=0
            if task=="ccpp":
                locals=[identity(r) for r in prior if identity(r)["model"] in {"exact-vacuum","vacuum-kernel","local-linear"}]
                controls=[plans.local_base(task,cfg),*locals[:9]]
                for spec in controls:
                    if spec.get("spline"):
                        queue.add(task,phase,dict(spec,fuse="spline"),count)
                        count+=1
            onnx=all(importlib.util.find_spec(lib) for lib in ("onnx","onnxruntime"))
            for spec in shortlist[:50]:
                n=spec["model"]
                if n=="logit":
                    for fuse in ("f64","f32",*(["onnx"] if onnx else [])):
                        queue.add(task,phase,dict(spec,fuse=fuse),2*count+ti)
                        count+=1
                if n in {"cat","xgb","lgbm"}:
                    for factor in (.25,.5,.75):
                        queue.add(task,phase,dict(spec,trees=max(8,int(spec["trees"]*factor))),
                                  2*count+ti)
                        count+=1
                if n in {"tabm","pgad"}:
                    for width in (8,16,24):
                        queue.add(task,phase,dict(spec,width=width),2*count+ti)
                        count+=1
            if task=="occupancy":
                for row in prior[:4]:
                    base=identity(row)
                    for strength in (.1,1,10):
                        queue.add(task,phase,dict(model="calibrated",base=base,view=base["view"],ratio=0,method="local",
                                                  window=base.get("window",1),calibration_C=strength),2*count+ti)
                        count+=1
        elif phase == "F" and prior:
            compressed=[r for r in prior if r["phase"]=="E"]
            chosen = [*prior[:5], *by_family(prior,1)[:9], *compressed[:3]]
            anchors = [r for r in prior if identity(r)["model"] in {"archive","legacy-LogisticRegression"}]
            chosen = list({r["id"]:r for r in [*chosen,*anchors]}.values())
            save_json(ROOT / f"confirm-{task}.json", [r["id"] for r in chosen])
            for i,r in enumerate(chosen):
                s = identity(r)
                # Stage D mixtures can reuse independent confirmed component fits.
                for j,seed in enumerate(SEEDS[1:]):
                    queue.add(task,phase,s,10*i+j*2+ti,seed)
                queue.add(task,phase,s,10*i+6,42,"group" if task=="ccpp" else "alternate")
    queue.stage(phase,"planned")


def mixture_view(members):
    return "temporal" if any(s["view"] in {"temporal","sequence","mix-temporal"} for s in members) else "raw"


def mix(a,b,weight):
    return dict(model="mix",ratio=0,method="local",view=mixture_view([a,b]),
                window=max(a.get("window",1),b.get("window",1)),
                members=[a,b],weights=[weight,1-weight])


def status(queue, phase, start, deadline, limits, running=0):
    now=local()
    counts=queue.counts()
    best={task:None for task in plans.TASKS}
    for task in best:
        selected=queue.candidates(task,limit=1)
        if selected:
            row=selected[0]
            best[task]=dict(model=group(identity(row)),score=row["score"],
                            nominal=json.loads(row["result"])["nominal"],phase=row["phase"])
    speed = ROOT / "inference.json"
    measured=plans.read(speed) if speed.exists() else {}
    phase_counts=queue.counts(phase)
    finished=sum(phase_counts.get(k,0) for k in ("complete","pruned","failed"))
    estimates = []
    for lane,n in limits.items():
        n_wait=queue.db.execute("SELECT count(*) FROM trials WHERE phase=? AND device=? AND state='pending'",(phase,lane)).fetchone()[0]
        mean=queue.db.execute("SELECT avg(elapsed) FROM trials WHERE phase=? AND device=? AND state='complete'",(phase,lane)).fetchone()[0]
        if mean:
            estimates.append(mean*n_wait/max(1,n))
    predicted=max(estimates,default=None)
    value=dict(phase=phase,title=TITLES[phase],started=start.isoformat(),updated=now.isoformat(),
               seconds_elapsed=(now-start).total_seconds(),seconds_to_cutoff=max(0,(deadline-now).total_seconds()),
               eta_phase_seconds=predicted,counts=counts,phase_counts=phase_counts,running=running,
               best=best,inference=measured,resources=resources(),limits=limits)
    save_json(ROOT/"status.json",value)
    from .reporting import progress_report
    progress_report(queue,value)
    return value


def pools(gpu, cpu):
    values={"cpu":ProcessPoolExecutor(max_workers=cpu,mp_context=get_context("spawn"),
                                       initializer=worker.init,initargs=("cpu",))}
    if gpu:
        values["cuda"]=ProcessPoolExecutor(max_workers=gpu,mp_context=get_context("spawn"),
                                           initializer=worker.init,initargs=("cuda",))
    return values


def stop_executor(executor):
    active=list(executor._processes.values()) if executor._processes else []
    for proc in active:
        proc.terminate()
    executor.shutdown(wait=False,cancel_futures=True)
    for proc in active:
        proc.join(timeout=3)
        if proc.is_alive():
            proc.kill()
            proc.join()


def add_early_cpu(queue):
    cfg=dict(windows=[4,8,16,30],trees=100,epochs=24,teachers=["xgb+cat","extra+lgbm"])
    for ti,task in enumerate(plans.TASKS):
        gen=np.random.default_rng(6008+ti)
        plans_now=[identity(r) for r in by_family(
            [r for r in queue.candidates(task,phases=("A",),limit=250) if r["device"]=="cpu" and
             identity(r)["model"] not in {"archive","legacy-LogisticRegression"}],2)]
        if task=="ccpp":
            plans_now += [plans.local_base(task,cfg,model=n) for n in ("exact-vacuum","vacuum-kernel","local-linear")]
        if not plans_now:
            continue
        for i in range(1700):
            if i < len(plans_now)*5:
                j=i%len(plans_now)
            else:
                j=int(gen.choice(min(10,len(plans_now))))
            base=plans_now[j]
            s=plans.perturb(task,base,gen)
            queue.add(task,"B",s,-3400+2*i+ti)
        if task=="occupancy":
            for i,(name,ratio,view,weights) in enumerate(itertools.product(
                ("logit","cat","xgb","lgbm"),(.25,1,2,5),("raw","physical"),(0.35,1.0))):
                queue.add(task,"B",plans.proposal(task,cfg,name,ratio=ratio,view=view,
                          method="light-domain",synthetic_weight=weights),-3600+i)
    queue.stage("A-background","planned")


def preview():
    if not (ROOT/"inference.json").exists():
        with (ROOT/"benchmark-preview.log").open("ab",buffering=0) as out:
            return subprocess.Popen([sys.executable,"-m","pgad.last.finalize"],cwd=HOME,
                                    stdout=out,stderr=out)
    return None


def run_phase(queue,phase,executors,limits,start,deadline,cap):
    pending={}
    last=0
    stop_at=min(deadline,cap)
    benchmark=None
    while True:
        if STOP or local()>=stop_at:
            for p in executors.values():
                stop_executor(p)
            queue.db.execute("UPDATE trials SET state='pending' WHERE state='running'")
            queue.db.commit()
            if not STOP:
                queue.expire(phase,"Prazo da fase")
            return False
        if time.monotonic()-last>35:
            view=status(queue,phase,start,deadline,limits,len(pending))
            resources_now=view["resources"]
            last=time.monotonic()
            if view["counts"].get("complete",0) >= 100 and benchmark is None:
                benchmark=preview()
        if phase=="A" and queue.counts("A").get("pending",0)==0 and not any(r["phase"]=="A" for r,_ in pending.values()):
            # Let the already running B trials finish without starting further B work.
            if not pending:
                return True
            allow_background=False
        else:
            allow_background=phase=="A"
        if resources_now["disk_free_gib"] < 1.8:
            print("Piso de disco atingido. Preservando checkpoints.",flush=True)
            queue.expire(phase,"Piso de espaço em disco")
        for lane,executor in executors.items():
            if resources_now["ram_free_gib"] < 3 or resources_now.get("cpu_temp_c",0)>91:
                continue
            if lane=="cuda" and (resources_now.get("gpu_temp_c",0)>83 or
                                 resources_now.get("vram_mib",0)>resources_now.get("vram_total_mib",8192)-1100):
                continue
            active=sum(row["device"]==lane for row,_ in pending.values())
            for _ in range(limits[lane]-active):
                row=queue.pop(phase,lane)
                if row is None and lane=="cpu" and allow_background:
                    if not queue.stage("A-background"):
                        add_early_cpu(queue)
                    row=queue.pop("B","cpu")
                if row is None:
                    break
                cutoff=None
                if row["phase"] in {"B","C"}:
                    cutoff=.78 if row["task"]=="occupancy" else -3.6
                time_budget=min(1400,max(30,int((stop_at-local()).total_seconds())))
                future=executor.submit(worker.guarded,row["task"],identity(row),row["seed"],row["protocol"],cutoff,time_budget)
                pending[future]=(row,time.monotonic())
        if phase=="D":
            # Algebra on already held-out predictions, never fit in this phase.
            row=queue.pop(phase,"oof")
            if row:
                begin=time.monotonic()
                try:
                    state,result,error=worker.mixture_trial(row["task"],identity(row),row["seed"])
                except Exception as err:
                    state,result,error="failed",None,str(err)
                queue.finish(row,state,result,error,time.monotonic()-begin)
                continue
        if not pending:
            waiting=queue.counts(phase).get("pending",0)
            if not waiting:
                return True
            if resources_now["ram_free_gib"]>=3 and "cuda" not in executors:
                queue.db.execute("UPDATE trials SET state='failed',error='CUDA indisponível' WHERE phase=? AND device='cuda' AND state='pending'",(phase,))
                queue.db.commit()
            time.sleep(4)
            continue
        done,_=wait(tuple(pending),timeout=2,return_when=FIRST_COMPLETED)
        for future in done:
            row,begin=pending.pop(future)
            try:
                state,result,error=future.result()
            except Exception as err:
                raise RuntimeError(f"Falha em executor {row['device']}") from err
            queue.finish(row,state,result,error,time.monotonic()-begin)


def main(args):
    global STOP
    def request_stop(signum,frame):
        global STOP
        STOP=True
    signal.signal(signal.SIGINT,request_stop)
    signal.signal(signal.SIGTERM,request_stop)
    ROOT.mkdir(parents=True,exist_ok=True)
    deadline=settings(args)
    finish=datetime.fromisoformat(args.delivery)
    if not finish.tzinfo:
        finish=finish.replace(tzinfo=TZ)
    start_file=ROOT/"execution.json"
    with FileLock(str(ROOT/"run.lock"),timeout=0):
        (ROOT/"pid").write_text(str(os.getpid()))
        queue=Queue(DB)
        start=local()
        if start_file.exists():
            start=datetime.fromisoformat(plans.read(start_file)["started"])
        cpu=min(14,max(1,len(os.sched_getaffinity(0))-4),max(1,int((psutil.virtual_memory().available/2**30-4)/.9)))
        if args.cpu:
            cpu=min(cpu,args.cpu)
        capacity=resources()
        gpu=0
        if "gpu_percent" in capacity:
            free=capacity["vram_total_mib"]-capacity["vram_mib"]
            gpu=2 if free>5800 and capacity["ram_free_gib"]>12 else 1
        limits={"cpu":cpu}
        if gpu:
            limits["cuda"]=gpu
        save_json(start_file,dict(started=start.isoformat(),deadline=deadline.isoformat(),delivery=finish.isoformat(),limits=limits))
        manifest=ROOT/"search-manifest.json"
        from ..data import digest,partition
        from ..experiment import file_hash
        code={p.name:file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
        partitions={t:digest(partition(t)) for t in plans.TASKS}
        if manifest.exists():
            evidence=plans.read(manifest)
            if evidence["partitions"]!=partitions or evidence["config"]!=worker.CFG:
                raise ValueError("Partição ou configuração de treino mudou entre retomadas")
            if evidence["code"]!=code:
                evidence.setdefault("revisions",[]).append(dict(at=local().isoformat(),previous=evidence["code"]))
                evidence["code"]=code
                save_json(manifest,evidence)
        else:
            save_json(manifest,dict(config=worker.CFG,partitions=partitions,code=code))
        if local()>=deadline or (ROOT/"decisao.json").exists():
            from .finalize import complete
            complete(queue,finish)
            return
        executor=pools(gpu,cpu)
        fractions=[.18,.63,.83,.90,.93,1.]
        hours=deadline-start
        try:
            for phase,fraction in zip(PHASES,fractions,strict=True):
                if STOP:
                    break
                if queue.stage(phase)=="done":
                    continue
                enqueue(queue,phase)
                queue.stage(phase,"running")
                cap=min(deadline,max(start+hours*fraction,local()+hours*.015))
                print(f"{local().isoformat()} fase {phase} até {cap.isoformat()}",flush=True)
                finished=run_phase(queue,phase,executor,limits,start,deadline,cap)
                if STOP:
                    break
                queue.stage(phase,"done")
                status(queue,phase,start,deadline,limits)
                if not finished and local()<deadline:
                    executor=pools(gpu,cpu)
                if local()>=deadline:
                    break
        finally:
            for p in executor.values():
                if p._processes:
                    stop_executor(p)
        if STOP:
            print("Pausa segura. Os folds salvos serão reutilizados.",flush=True)
            return
        status(queue,"entrega",start,deadline,limits)
        from .finalize import complete
        complete(queue,finish)
        status(queue,"concluido",start,deadline,limits)


def watch():
    import sys
    path=ROOT/"status.json"
    while True:
        if path.exists():
            s=plans.read(path)
            r=s["resources"]
            print("\033[2J\033[H",end="")
            print(f"PGAD etapa4  {s['updated']}  •  {s['phase']} {s['title']}")
            print("Geral",s["counts"],"Fase",s["phase_counts"])
            print(f"Decorrido {s['seconds_elapsed']/60:.1f} min | corte em {s['seconds_to_cutoff']/60:.1f} min")
            if s["eta_phase_seconds"] is not None:
                print(f"Tempo bruto da fila da fase {s['eta_phase_seconds']/60:.0f} min (antes do limite)")
            for task,best in s["best"].items():
                if best:
                    print(task,best)
            if s["inference"]:
                print("p95 entre candidatos competitivos",s["inference"])
            print(f"CPU {r['cpu_percent']}%  RAM {r['ram_gib']}/{r['ram_total_gib']} GiB")
            print(f"GPU {r.get('gpu_percent','—')}%  VRAM {r.get('vram_mib','—')}/{r.get('vram_total_mib','—')} MiB",
                  f"temperatura GPU {r.get('gpu_temp_c','—')} °C  CPU {r.get('cpu_temp_c','—')} °C")
        else:
            print("Aguardando a primeira consolidação.")
        sys.stdout.flush()
        time.sleep(4)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("run","watch","stop","finish"))
    parser.add_argument("--until",default="2026-12-06T15:30:00-03:00")
    parser.add_argument("--delivery",default="2026-12-06T18:00:00-03:00")
    parser.add_argument("--cpu",type=int)
    args=parser.parse_args()
    if args.command=="watch":
        watch()
    elif args.command=="stop":
        pid=int((ROOT/"pid").read_text())
        command=psutil.Process(pid).cmdline()
        if "pgad.last.run" not in command or "run" not in command:
            raise SystemExit("O PID registrado não pertence ao orquestrador PGAD")
        os.kill(pid,signal.SIGTERM)
    else:
        if args.command=="run":
            main(args)
            if STOP:
                sys.stdout.flush()
                sys.stderr.flush()
                os._exit(0)
        else:
            from .finalize import complete
            deadline=datetime.fromisoformat(args.delivery)
            with FileLock(str(ROOT/"run.lock"),timeout=0):
                complete(Queue(DB),deadline)
