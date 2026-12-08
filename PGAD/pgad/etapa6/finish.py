"""Confirm matched recipes, freeze the decisions, then run official evaluation."""

from collections import defaultdict
from datetime import timedelta
from itertools import combinations
from pathlib import Path
from shutil import copy2
import csv
import pickle
import subprocess

import numpy as np

from ..config import load
from ..data import HOME, partition
from ..etapa5 import protocol as p, search as engine
from ..etapa5.delivery_inference import AdditiveLogits, CubicTrend
from ..etapa5.release import measured
from ..experiment import environment, file_hash, final
from ..io import atomic, key, save_json
from ..last.models import Bundle
from .search import (HISTORICAL, REPORT_END, ROOT, SCENARIOS, TRAIN_END,
                     evaluate_folds, locate)

TASKS = ("occupancy", "ccpp")
PREVIOUS = HOME / "entrega-etapa5b"
DEPLOY = ROOT / "implantacao"
ELIGIBLE_MS = 2.
NOMINAL_MARGIN = .004
VACUUM_MARGIN = .10


def model_id(spec):
    return p.model_id(spec)


def existing_specs(task):
    archive = p.read(HISTORICAL / "finalistas.json")
    known = {model_id(r["spec"]): r["spec"] for r in archive["details"][task]["rows"]}
    with (HISTORICAL / f"ranking-{task}.csv").open() as stream:
        strata = defaultdict(int)
        for i, row in enumerate(csv.DictReader(stream)):
            group = row["family"], row["view"], row["generator"] == "reais"
            if (i < (80 if task == "occupancy" else 45) or strata[group] < 2):
                import json
                known.setdefault(row["id"], json.loads(row["spec"]))
                strata[group] += 1
    return known


def screening(queue, task):
    import json

    specs = existing_specs(task)
    observed = {}
    for row in queue.db.execute(
        "SELECT spec,result FROM trials WHERE task=? AND state='complete' AND phase IN ('S','R')", (task,)
    ):
        spec = json.loads(row["spec"])
        identifier = model_id(spec)
        specs[identifier] = spec
        observed[identifier] = json.loads(row["result"])
    for row in p.read(ROOT / "reuso-direto.json"):
        if row["task"] == task:
            spec = row["spec"]
            specs[model_id(spec)] = spec
    rows = []
    for identifier, spec in specs.items():
        if identifier in observed:
            result = observed[identifier]
        elif (cached := locate(task, spec)) is not None:
            result = evaluate_folds(task, p.records(cached))
        else:
            continue
        rows.append(dict(id=identifier,spec=spec,metrics=result,
                         rank=result.get("robust_score", result["score"]),
                         origin="6A" if identifier in observed else "OOF arquivado"))
    rows.sort(key=lambda r: (-r["rank"], r["id"]))
    return rows


def add_committee(queue, task, rows):
    by_kind = defaultdict(int)
    basis = []
    for row in rows:
        spec = row["spec"]
        group = spec["model"], spec["view"]
        if spec["model"] == "mix" or by_kind[group] >= 2:
            continue
        by_kind[group] += 1
        basis.append(row)
        if len(basis) == (18 if task == "occupancy" else 12):
            break
    old = p.read(HISTORICAL / "finalistas.json")["winners"][task]["spec"]
    for spec in old.get("members", ()):
        if not any(spec == row["spec"] for row in basis):
            basis.append(dict(id=model_id(spec),spec=spec))
    cached = {r["id"]: p.records(locate(task,r["spec"])) for r in basis if locate(task,r["spec"])}
    scored = []
    for a, b in combinations([r for r in basis if r["id"] in cached],2):
        if p.now() >= TRAIN_END - timedelta(minutes=2):
            break
        parts = [cached[a["id"]], cached[b["id"]]]
        members = [a["spec"], b["spec"]]
        for w in (.25,.5,.75):
            view = "temporal" if any(s["view"] in {"temporal","sequence"} for s in members) else "raw"
            spec = dict(model="mix",view=view,ratio=0,method="local",window=max(s.get("window",1) for s in members),
                        members=members,weights=[w,1-w])
            if locate(task,spec):
                continue
            records = engine.blend_blocks(task,parts,spec["weights"])
            result = evaluate_folds(task,records)
            scored.append((dict(id=model_id(spec),spec=spec,metrics=result,
                                rank=result.get("robust_score",result["score"]),origin="Combinação OOF 6A"), records))
    scored.sort(key=lambda pair: (-pair[0]["rank"], pair[0]["id"]))
    for row, records in scored[:8]:
        spec = row["spec"]
        trial = queue.by_id(queue.add(task,"D",spec,0))
        dest = p.cache_dir(ROOT,task,spec)
        for i, rec in enumerate(records):
            with atomic(dest / f"fold-{i}.npz") as output:
                np.savez_compressed(output, **rec)
        queue.finish(trial,"complete",row["metrics"],None,0)
        rows.append(row)
    rows.sort(key=lambda r: (-r["rank"],r["id"]))
    return len(scored)


def sources(task):
    out = {}
    for path in (HISTORICAL / "bundles" / task).glob("*.json"):
        record = p.read(path)
        path_model = HOME / record["path"]
        if path_model.is_file():
            out[path.stem] = str(path_model)
    return out | {k: v for k,v in engine.stored_models(task).items() if Path(v).is_file()}


def refinement(queue, started=None, phase="R"):
    """Follow only families identified on development, with matched controls."""
    import json

    rng = np.random.default_rng(61043)
    if not queue.stage("refine"):
        archive = p.read(HISTORICAL / "finalistas.json")["winners"]
        for task in TASKS:
            rows = [(json.loads(raw),json.loads(result)) for raw,result in queue.db.execute(
                "SELECT spec,result FROM trials WHERE phase='S' AND task=? AND state='complete'",(task,))]
            rows.sort(key=lambda r:-r[1].get("robust_score",r[1]["score"]))
            base = [s for s,_ in rows[:12 if task=="occupancy" else 9]]
            base.extend(archive[task]["spec"]["members"])
            for index,initial in enumerate(base):
                for j in range(18 if task=="occupancy" else 11):
                    spec=dict(initial)
                    if task=="occupancy":
                        if j==0:
                            spec["ratio"]=0
                        elif j<5 and spec["view"] not in ("temporal","sequence"):
                            spec.update(ratio=.15,method=["drift","light-domain","physics","noise"][j-1])
                        else:
                            spec.update(C=initial.get("C",1)*float(rng.choice([.55,.75,1.25,1.7])),
                                        positive=initial.get("positive",1)*float(rng.choice([.7,.9,1.15,1.3])))
                            if spec["model"]=="additive":
                                spec["spline"]=int(rng.choice([7,10,15,20,24,28]))
                    else:
                        spec["metric"]=(np.asarray(spec["metric"])*np.exp(rng.normal(0,.075,4))).round(7).tolist()
                        spec["neighbors"]=int(rng.choice([5,6,7,8,9,10]))
                        if spec["model"]=="vacuum-kernel" and j%3:
                            spec["length"]*=float(rng.choice([.83,.92,1.1,1.2]))
                            spec["nugget"]*=float(rng.choice([.82,.92,1.1,1.2]))
                    if locate(task,spec) is None:
                        queue.add(task,phase,spec,4*j+index+(task=="ccpp"))
        queue.stage("refine","queued")
    if started is None:
        return
    limit=min(TRAIN_END-timedelta(minutes=6),p.now()+timedelta(minutes=3))
    if queue.counts("R").get("pending") and p.now()<limit:
        engine.train_loop(queue,"R",limit,started)


def shortlist(queue, task, rows):
    prior = p.read(HISTORICAL / "finalistas.json")["winners"][task]
    incumbent = next(r for r in rows if r["id"] == prior["id"])
    if task == "occupancy":
        candidates = [r for r in rows if r["metrics"]["score"] >= incumbent["metrics"]["score"] - .007]
    else:
        candidates = [r for r in rows if r["rank"] >= incumbent["rank"] - .012]
    diverse = {}
    for r in candidates:
        group = r["spec"]["model"], r["spec"]["view"]
        diverse.setdefault(group, r)
    chosen = list({r["id"]:r for r in [*candidates[:8], *list(diverse.values())[:7], incumbent]}.values())
    alternate = "alternate" if task == "occupancy" else "group"
    work = []
    cached_models = sources(task)
    for i,r in enumerate(chosen):
        spec = r["spec"]
        for priority, seed, protocol in ((0,42,alternate),(1,137,"primary"),(2,913,"primary")):
            if not locate(task,spec,seed,protocol):
                queue.add(task,"F",spec,i*3+priority,seed,protocol)
        if r != incumbent:
            work.append((task,spec,r["metrics"],cached_models.get(r["id"])))
    return incumbent, chosen, work


def seasonal_cut(blocks):
    y = p.flatten(blocks,"target").astype(bool)
    raw = p.flatten(blocks)
    nominal_cut = p.operating_cut(y,raw)
    nominal_f1 = p.f1(y,raw>=nominal_cut)
    grid = np.unique(np.r_[np.linspace(.005,.995,119),nominal_cut,
                           np.quantile(raw,np.linspace(.05,.995,65))])
    scores = []
    for condition in ("prediction",*SCENARIOS):
        values = p.flatten(blocks,condition)
        order = np.argsort(values)
        bound = np.searchsorted(values[order],grid,side="left")
        true_count = y.sum() - np.r_[0,np.cumsum(y[order])][bound]
        scores.append(2 * true_count / np.maximum(1,y.sum()+len(y)-bound))
    clean, *stress = scores
    value = .65 * clean + .25 * np.mean(stress,axis=0) + .10 * np.min(stress,axis=0)
    value[clean < nominal_f1-.003] = -1
    return float(grid[np.argmax(value - 1e-8*abs(grid-.5))])


def robust_policy(blocks):
    y = p.flatten(blocks,"target").astype(bool)
    cuts, prior = [], []
    for i, row in enumerate(blocks):
        other = blocks[:i] + blocks[i+1:]
        cuts.append(seasonal_cut(other) if any(r["target"].any() for r in other) else .5)
        prior.append(seasonal_cut(blocks[:i]) if any(r["target"].any() for r in blocks[:i]) else .5)
    def score(cond, values):
        return p.f1(y,np.concatenate([row[cond]>=cut for row,cut in zip(blocks,values,strict=True)]))
    nominal = score("prediction",cuts)
    prequential = score("prediction",prior)
    stress = {c:score(c,cuts) for c in SCENARIOS}
    result = .62*nominal + .13*prequential + .15*np.mean(list(stress.values())) + .10*min(stress.values())
    return dict(score=nominal,prequential_f1=prequential,stress_cv=stress,
                robust_score=float(result),cut=seasonal_cut(blocks))


def confirmation(task, row, policy):
    alternate = "alternate" if task == "occupancy" else "group"
    result = {}
    for label, seed, protocol in (("42",42,"primary"),("137",137,"primary"),("913",913,"primary"),("alternate",42,alternate)):
        source = locate(task,row["spec"],seed,protocol)
        if source is None:
            return None
        cached = p.records(source)
        result[label] = robust_policy(cached) if policy=="stress" else evaluate_folds(task,cached)
    primary = [result[k] for k in ("42","137","913")]
    clean = float(np.mean([r["score"] for r in primary]))
    score = clean
    if task == "occupancy":
        score = .8*float(np.mean([r["robust_score"] for r in primary]))+.2*result["alternate"]["robust_score"]
    return dict(row,policy=policy,primary=clean,seed_sd=float(np.std([r["score"] for r in primary])),
                alternate=result["alternate"]["score"],decision=score,cut=result["42"]["cut"],parts=result)


def optimize(task, reference, frame):
    import copy
    native = copy.deepcopy(reference)
    members = getattr(native,"members",[native])
    for member in members:
        if not isinstance(member,Bundle):
            continue
        if task == "occupancy" and member.spec["model"] == "additive" and member.center is not None:
            member.predictor = AdditiveLogits.from_bundle(member)
            member.center = member.scale = None
        residual = member.predictor
        if task == "ccpp" and hasattr(residual,"trend") and hasattr(residual.trend,"splines"):
            residual.trend = CubicTrend.from_trend(residual.trend)
    before, after = reference.predict(frame),native.predict(frame)
    error = float(np.max(abs(before-after)))
    if not np.allclose(before,after,rtol=0,atol=1e-10) or (
        task=="occupancy" and not np.array_equal(before>=reference.threshold,after>=native.threshold)
    ):
        return reference,0.
    return native,error


def benchmark(task, row):
    path = ROOT / "bundles" / task / (row["id"]+".pkl")
    if not path.is_file():
        return None
    frame = partition(task)
    reference = pickle.loads(path.read_bytes())
    reference.threshold = row["cut"]
    native, parity = optimize(task,reference,frame)
    name = row["id"] + "-" + row["policy"]
    original = DEPLOY / task / (name + ".referencia.pkl")
    output = DEPLOY / task / (name + ".pkl")
    for target, model in ((original,reference),(output,native)):
        with atomic(target) as out:
            pickle.dump(model,out,protocol=5)
    spec = row["spec"]
    window = spec.get("window",1) if spec["view"] in ("sequence","temporal") else 1
    results = [measured(output,frame,task,window,35) for _ in range(3)]
    run = sorted(results,key=lambda x:x["latency_p95_ms"])[1]
    return dict(benchmark=run, runs=results,path=str(output.relative_to(HOME)),
                reference=str(original.relative_to(HOME)), parity=parity)


def decide(task, incumbent, chosen):
    base = confirmation(task,incumbent,"nominal")
    assert base is not None
    previous = p.read(PREVIOUS / "modelos/receitas-e-exportacoes.json")[task]["export"]
    base.update(retained=True, benchmark=previous["benchmark"])
    finalists = []
    for r in chosen:
        if r["id"] == incumbent["id"]:
            continue
        for policy in (("nominal","stress") if task=="occupancy" else ("nominal",)):
            row = confirmation(task,r,policy)
            if not row:
                continue
            if task=="occupancy":
                admissible=(row["primary"] >= base["primary"]-NOMINAL_MARGIN and
                            row["alternate"] >= base["alternate"]-NOMINAL_MARGIN and
                            row["decision"] >= base["decision"]+.001)
            else:
                admissible=(row["primary"] >= base["primary"]+.001 and
                            row["alternate"] >= base["alternate"]-VACUUM_MARGIN)
            row["validation_eligible"] = admissible
            finalists.append(row)
    finalists.sort(key=lambda r:-r["decision"])
    accepted=[]
    for row in [r for r in finalists if r["validation_eligible"]][:5]:
        if p.now() > REPORT_END-timedelta(seconds=60):
            break
        try:
            result=benchmark(task,row)
        except (ValueError, OSError, TimeoutError, subprocess.SubprocessError) as exc:
            row["benchmark_error"]=str(exc)
            continue
        if result:
            row.update(result)
            if row["benchmark"]["latency_p95_ms"] <= ELIGIBLE_MS:
                accepted.append(row)
    if not accepted:
        return base,[base,*finalists]
    tol = .0004 if task=="occupancy" else .0005
    near = [r for r in accepted if accepted[0]["decision"]-r["decision"]<=tol]
    return min(near,key=lambda r:r["benchmark"]["latency_p95_ms"]),[base,*finalists]


def seal(winners):
    recorded={}
    previous = p.read(HISTORICAL / "decisao-validacao.json")["tasks"]
    for task,row in winners.items():
        if row.get("retained"):
            recorded[task]=dict(previous[task],retained=True,id=row["id"],policy="nominal")
            continue
        root=ROOT/task
        cfg=load("unrestricted",dict(p.worker.CFG,device="cpu"))
        environment(root,task,cfg)
        family=row["spec"]["model"]+"-"+row["id"][:7]
        dest=root/"models"/(family+".pkl")
        dest.parent.mkdir(exist_ok=True)
        copy2(HOME/row["path"],dest)
        record=dict(spec=row["spec"],confirmation=row["parts"],decision=row["decision"])
        recipe=root/"confirmation"/(family+".json")
        save_json(recipe,record)
        frozen=dict(family=family,threshold=row["cut"],rule=row["policy"],manifest=key(p.read(root/"manifest.json")),
                    model_sha256=file_hash(dest))
        save_json(root/"frozen.json",frozen)
        recorded[task]=dict(run="etapa6",id=row["id"],policy=row["policy"],frozen=frozen,
            recipe_sha256=file_hash(recipe),baseline=previous[task]["baseline"],retained=False)
    return dict(sealed_at=p.now().isoformat(),tasks=recorded,
                rationale="Seleção por F1 nominal e robusto para Occupancy e RMSE para CCPP, com critérios de transferência e p95.")


def official(decision,winners):
    output={}
    for task,choice in decision["tasks"].items():
        root=HOME/"runs"/choice["run"]/task
        if not choice["retained"]:
            cfg=load("unrestricted",dict(p.worker.CFG,device="cpu"))
            recipe=root/"confirmation"/(choice["frozen"]["family"]+".json")
            assert file_hash(recipe) == choice["recipe_sha256"]
            assert p.read(root/"frozen.json") == choice["frozen"]
            final(root,task,cfg)
            a=pickle.loads((HOME/winners[task]["reference"]).read_bytes())
            b=pickle.loads((root/"models"/(choice["frozen"]["family"]+".pkl")).read_bytes())
            parity={}
            for name,data in partition(task,final=True).items():
                before,after=a.predict(data),b.predict(data)
                np.testing.assert_allclose(before,after,atol=1e-10,rtol=0)
                if task=="occupancy":
                    np.testing.assert_array_equal(before>=a.threshold,after>=b.threshold)
                parity[name]=float(np.max(abs(before-after)))
            winners[task]["official_parity"]=parity
        evaluation=p.read(root/"final/metrics.json")
        assert evaluation["frozen"] == choice["frozen"]
        output[task]=evaluation["results"]
    save_json(ROOT/"metricas-oficiais.json",output)


def finish(queue, started):
    report = ROOT/"consolidado.json"
    decision_path=ROOT/"decisao-validacao.json"
    if decision_path.exists():
        record=p.read(report)
        official(p.read(decision_path),record["winners"])
        save_json(report,record)
        return
    refinement(queue,started)
    ranks, count, work, bundles = {}, {}, {}, []
    for task in TASKS:
        ranks[task]=screening(queue,task)
        count[task]=add_committee(queue,task,ranks[task])
        incumbent,chosen,fit=shortlist(queue,task,ranks[task])
        work[task] = incumbent,chosen
        bundles.extend(fit)
        with atomic(ROOT/f"ranking-{task}.csv","w") as f:
            writer=csv.writer(f)
            writer.writerow(("id","family","view","origin","rank","nominal"))
            for row in ranks[task]:
                writer.writerow((row["id"],row["spec"]["model"],row["spec"]["view"],row["origin"],
                                 row["rank"],row["metrics"]["score"]))
    queue.db.commit()
    if p.now()<TRAIN_END:
        engine.train_loop(queue,"F",TRAIN_END,started,engine.Packages(bundles))
    engine.report_status(queue,"consolidando",0,started)
    winners,finalists={},{}
    for task,(incumbent,chosen) in work.items():
        winners[task],finalists[task]=decide(task,incumbent,chosen)
    by_axis=dict(queue.db.execute("SELECT task,count(*) FROM trials WHERE phase IN ('S','R') AND state='complete' GROUP BY task"))
    by_device={f"{a}/{b}":v for a,b,v in queue.db.execute(
        "SELECT task,device,count(*) FROM trials WHERE phase IN ('S','R') AND state='complete' GROUP BY task,device")}
    data=dict(winners=winners,finalists=finalists,counts=queue.counts(),by_axis=by_axis,
              by_device=by_device,ensembles=count,ranked={k:len(v) for k,v in ranks.items()})
    save_json(report,data)
    decision=seal(winners)
    save_json(decision_path,decision)
    official(decision,winners)
    save_json(report,data)
    engine.report_status(queue,"concluido",0,started)
    print(p.now().isoformat(), "Validação e avaliação consolidadas",flush=True)
