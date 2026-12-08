"""Consolidate internal results by the deadline; official evaluation is a separate command."""

import argparse
import csv
import json
import os
import pickle
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from ..config import load
from ..data import COLS, HOME, TARGET, partition
from ..experiment import environment, file_hash
from ..io import atomic, key, save_json
from . import protocol as p

ROOT=p.ROOT
REPORT=HOME/"ETAPA5A_RESULTADOS.md"
DECISION=ROOT/"decisao-validacao.json"


def detailed(task,spec,seed=42,protocol="primary",cut=None):
    path=p.locate(task,spec,seed,protocol)
    if path is None:
        return None
    return p.summary(task,p.records(path),fixed_cut=cut)


def confirmed(task,row):
    spec=row["spec"]
    primary={str(seed):m for seed in p.worker.SEEDS if (m:=detailed(task,spec,seed)) is not None}
    alternative=detailed(task,spec,42,"alternate" if task=="occupancy" else "group")
    if not primary:
        return None
    complete=len(primary)==3 and alternative is not None
    avg=float(np.mean([m["score"] for m in primary.values()]))
    decision=.8*avg+.2*alternative["score"] if task=="occupancy" and alternative else avg
    return dict(row,primary=primary,alternate=alternative,complete=complete,score_mean=avg,
                decision=decision,cut=primary["42"]["cut"],seed_sd=float(np.std([m["score"] for m in primary.values()])))


def budget_seconds():
    return (p.REPORT_END-p.now()).total_seconds()


def measured(path,dev,task,window,limit=32):
    columns=COLS[task]+(["date"] if task=="occupancy" else [])
    env=dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="")
    out=subprocess.run([sys.executable,"-m","pgad.bench_worker",str(path.resolve())],
        cwd=HOME,input=pickle.dumps((dev[columns],window,512)),stdout=subprocess.PIPE,
        env=env,check=True,timeout=limit)
    return json.loads(out.stdout)


def model_name(row):
    return row["spec"].get("family",row["spec"]["model"])


def tables(queue):
    from .search import merge

    result={}
    for task in p.TASKS:
        base=merge(queue,task)
        by_id={r["id"]:r for r in base}
        ensemble=ROOT/f"ensembles-{task}.json"
        if ensemble.exists():
            for r in p.read(ensemble):
                r["origin"]="OOF"
                by_id.setdefault(r["id"],r)
        ranking=sorted(by_id.values(),key=lambda r:(-r["ranking"],r["id"]))
        with atomic(ROOT/f"ranking-{task}.csv","w") as stream:
            fields=("position","id","family","origin","ranking","f1_cv","f1_prequential","rmse_cv","threshold",
                    "ratio","view","generator","spec")
            writer=csv.DictWriter(stream,fields)
            writer.writeheader()
            for index,row in enumerate(ranking,1):
                m=row["metrics"]
                s=row["spec"]
                writer.writerow(dict(position=index,id=row["id"],family=model_name(row),origin=row["origin"],
                    ranking=row["ranking"],f1_cv=m.get("nominal_f1"),f1_prequential=m.get("prequential_f1"),
                    rmse_cv=-m["score"] if task=="ccpp" else None,threshold=m.get("cut"),
                    ratio=s.get("ratio",0),view=s["view"],generator=s.get("method") if s.get("ratio") else "reais",
                    spec=json.dumps(s,sort_keys=True)))
        result[task]=ranking
    return result


def candidates(queue,rankings):
    from .search import incumbent_row, stored_models

    p.worker.ROOT=ROOT
    p.initialize("cpu")
    old_short=ROOT/"shortlist.json"
    proposed=p.read(old_short) if old_short.exists() else {t:[] for t in p.TASKS}
    details={}
    for task in p.TASKS:
        spec,frozen_cut=incumbent_row(task)
        identifier=p.model_id(spec)
        anchor=next(r for r in rankings[task] if r["id"]==identifier)
        old_deployed=detailed(task,spec,cut=frozen_cut)
        chosen=p.read(p.OLD/task/"selection.json")["selection"]
        audit=dict(frozen_threshold=frozen_cut,old_weighted_cut=p.worker.choose_cut(p.records(p.locate(task,spec))) if task=="occupancy" else None,
                   nominal_policy=old_deployed,archived_decision_score=chosen["decision_score"],
                   same_recipe_new_cut=detailed(task,spec))
        if task=="occupancy":
            legacy=next((r for r in rankings[task] if r["spec"]["model"]=="legacy-LogisticRegression"),None)
            audit["historical_logistic"]=confirmed(task,legacy) if legacy else None
        shortlist=list({r["id"]:r for r in [*proposed.get(task,[]),anchor]}.values())
        outcomes=[m for row in shortlist if (m:=confirmed(task,row)) is not None]
        paths=stored_models(task)
        for row in outcomes:
            meta=ROOT/"bundles"/task/(row["id"]+".json")
            if not meta.exists() and (source:=paths.get(row["id"])) and budget_seconds()>110:
                # Loading and transforming an already fitted model never trains after cutoff.
                p.package(task,row["spec"],source,dict(cut=row["cut"]),min(18,int(budget_seconds()-80)))
            if meta.exists():
                row["bundle"]=p.read(meta)
        details[task]=dict(rows=outcomes,incumbent=identifier,audit=audit)
    return details


def select(details):
    out={}
    for task,data in details.items():
        rows=data["rows"]
        anchor=next(r for r in rows if r["id"]==data["incumbent"])
        viable=[r for r in rows if r["complete"] and r.get("bundle")]
        if task=="ccpp":
            # Keep extrapolation close to the previous recipe. Primary rank remains RMSE.
            worst=anchor["alternate"]["score"]-.15
            viable=[r for r in viable if r["alternate"]["score"]>=worst]
        viable.sort(key=lambda r:(-r["decision"],r["id"]))
        benchmark_first=list({r["id"]:r for r in [*viable[:8],anchor]}.values())
        frame=p.worker.FRAMES[task]
        for r in benchmark_first:
            if budget_seconds()<75 or not r.get("bundle"):
                continue
            path=HOME/r["bundle"]["path"]
            window=r["spec"].get("window",1) if r["spec"]["view"] in {"temporal","sequence"} else 1
            target=ROOT/"benchmarks"/task/(r["id"]+".json")
            if target.exists():
                r["benchmark"]=p.read(target)
                continue
            try:
                value=measured(path,frame,task,window,min(32,max(4,int(budget_seconds()-65))))
                save_json(target,value)
                r["benchmark"]=value
            except (OSError,subprocess.SubprocessError,ValueError) as error:
                r["benchmark_error"]=str(error)
        viable=[r for r in viable if r.get("benchmark")]
        if viable:
            best=viable[0]
            tolerance=.00035 if task=="occupancy" else .001
            near=[r for r in viable if best["decision"]-r["decision"]<=tolerance]
            result=min(near,key=lambda r:(r["benchmark"]["latency_p95_ms"],r["benchmark"]["model_bytes"]))
        else:
            result=anchor
        out[task]=result
    return out


def sealed_out(selected):
    cfg=load("unrestricted",dict(p.worker.CFG,device="cpu"))
    choices={}
    for task,row in selected.items():
        bundle=row.get("bundle")
        path=HOME/bundle["path"] if bundle else None
        if path is None or not path.exists():
            old=p.read(p.OLD/"decisao.json")["tasks"][task]
            choices[task]=dict(old,keep=True)
            continue
        root=ROOT/task
        environment(root,task,cfg)
        family=model_name(row).removeprefix("legacy-")+"-"+row["id"][:7]
        dest=root/"models"/f"{family}.pkl"
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():
            dest.symlink_to(path)
        frozen=dict(family=family,threshold=row["cut"],rule="F1 temporal e RMSE em validação interna",
                    manifest=key(p.read(root/"manifest.json")),model_sha256=file_hash(dest))
        save_json(root/"frozen.json",frozen)
        obs=[]
        for seed,res in row["primary"].items():
            cached=p.locate(task,row["spec"],int(seed))
            p.link_cache(task,row["spec"],int(seed),"primary",cached)
            oof=p.records(cached)
            y=p.flatten(oof,"target")
            pred={k:p.flatten(oof,k) for k in ("prediction","noise","drift")}
            obs.append(dict(seed=int(seed),threshold=res["cut"],score=res["score"],
                            metrics={k:p.worker.metrics(task,y,v,res["cut"]) for k,v in pred.items()}))
        conf=dict(spec=row["spec"],score_mean=row["score_mean"],score_std=row["seed_sd"],seeds=obs)
        save_json(root/"confirmation"/f"{family}.json",dict(selected="confirmed",variants={"confirmed":conf}))
        bench=row.get("benchmark")
        if bench:
            save_json(root/"preliminary-benchmark.json",bench)
            save_json(root/"leaderboard.json",[dict(bench,family=family,view=row["spec"]["view"],
                       selection_loss=-row["decision"],seed_sd=row["seed_sd"],pareto=True)])
        choices[task]=dict(run="etapa5a",frozen=frozen,recipe_sha256=file_hash(root/"confirmation"/f"{family}.json"),
                           baseline="MLP" if task=="occupancy" else "RandomForest")
    return dict(sealed_at=p.now().isoformat(),tasks=choices,
                rationale="Escolha exclusivamente por F1 dos folds cronológicos e RMSE no desenvolvimento.")


def text_report(queue,rankings,details=None,winners=None):
    details=details or {}
    winners=winners or {}
    old_count={t:sum(r["origin"].startswith("etapa4/") for r in ranking) for t,ranking in rankings.items()}
    lines=["# Etapa 5A • Última otimização computacional","",
           f"Atualizado em {p.now().isoformat()}. Corte de treino às 17h05 e consolidação até 17h15, horário de Brasília.","",
           "## Objetivo e proteção das partições","",
           "Na Etapa 4, Occupancy maximizou F1 ponderado por cenários (50% nominal e 50% de perturbações), com 80% do resultado principal e 20% de quatro cortes adicionais na decisão final. O limiar 0,10 também maximizou o F1 ponderado. O custo FP+3FN foi reportado como diagnóstico.",
           "",
           "A Etapa 5A maximiza o F1 nominal. A triagem ajusta o corte nos outros folds e verifica também um corte aprendido apenas em previsões anteriores, com 0,5 até haver exemplos positivos precedentes. Para a confirmação, a nota usa 80% da média das três seeds nos cinco folds principais e 20% do resultado nos quatro cortes cronológicos com embargo de 45 leituras. Ruído, deriva e variações de luz e CO₂ são diagnósticos. CCPP minimiza RMSE de validação e usa grupos de vácuo disjuntos como controle.",
           "",
           "Os folds reutilizados têm treinamento anterior à validação em Occupancy. A escolha do ponto operacional usa OOF da seed 42 e fica congelada no estimador dessa seed. A sobreposição de dados de treino entre folds e entre os dois protocolos limita estimativas de generalização. Os testes oficiais foram acessados historicamente no projeto e em rodadas anteriores. A Etapa 5A trabalha com desenvolvimento interno.",
           "",
           "## Trabalho executado","",
           f"Fila nova {queue.counts()}. Receitas de seed 42 reaproveitadas por eixo {old_count}.",
           "",
           "| Eixo | Receitas classificadas | Configurações novas concluídas | Ocorrências CUDA novas | CUDA adiadas da Etapa 4 completadas |",
           "|---|---:|---:|---:|---:|"]
    import sqlite3
    with sqlite3.connect(f"file:{p.OLD/'queue.sqlite'}?mode=ro",uri=True) as old:
        for task,ranked in rankings.items():
            rows=queue.db.execute("SELECT id,device FROM trials WHERE task=? AND state='complete'",(task,)).fetchall()
            deferred={row[0] for row in old.execute("SELECT id FROM trials WHERE task=? AND state='deferred'",(task,))}
            lines.append(f"| {task} | {len(ranked)} | {len(rows)} | {sum(r['device']=='cuda' for r in rows)} | {sum(r['id'] in deferred for r in rows)} |")
    for task,ranked in rankings.items():
        lines += ["",f"## {task.upper()}","",
                  "| ID | Família | Origem | F1 ou RMSE de triagem | F1 prequencial | Limiar |",
                  "|---|---|---|---:|---:|---:|"]
        for row in ranked[:12]:
            m=row["metrics"]
            value=-m["score"] if task=="ccpp" else m["nominal_f1"]
            chron=f"{m['prequential_f1']:.6f}" if task=="occupancy" else "—"
            cut=f"{m['cut']:.8f}" if "cut" in m and task=="occupancy" else "—"
            lines.append(f"| {row['id']} | {model_name(row)} | {row['origin']} | {value:.6f} | {chron} | {cut} |")
        if task in details:
            info=details[task]
            baseline=info["audit"]
            fixed=baseline["nominal_policy"]
            changed=baseline["same_recipe_new_cut"]
            if task=="occupancy":
                lines += ["",
                    f"Etapa 4, mesmo protocolo F1. Limiar congelado {baseline['frozen_threshold']:.6f}, F1 {fixed['score']:.6f}. "
                    f"Limiar recalibrado por F1 {changed['cut']:.8f}, F1 cruzado {changed['score']:.6f}.",
                    "",
                    "A versão original da logística usava RobustScaler, ponderação de classes e interações físicas, com divisão estratificada por leitura. "
                    "A comparação histórica está em runs/etapa4/logistica-diagnostico.json. A Etapa 5A avalia ajustes da família apenas nas partições internas."]
                if (logit:=baseline.get("historical_logistic")):
                    m=logit["primary"]["42"]
                    lines += [f"Logística histórica reajustada nos folds PGAD, F1 {m['score']:.6f}, "
                              f"F1 a 0,5 {m['f1_at_05']:.6f}, F1 prequencial {m['prequential_f1']:.6f}."]
            else:
                lines += ["",f"Etapa 4 nos mesmos folds, RMSE {abs(fixed['score']):.6f} MW. "
                          "O resultado já publicado de 2,75493 MW no holdout CCPP permanece preservado."]
            lines += ["","| ID | Família | Objetivo confirmado | Alternativo | Seeds | p95 CPU, ms |",
                      "|---|---|---:|---:|---:|---:|"]
            for r in sorted(info["rows"],key=lambda r:-r["decision"]):
                score=r["decision"] if task=="occupancy" else -r["decision"]
                alt=r["alternate"]
                alternate=f"{abs(alt['score']):.6f}" if alt else "—"
                perf=r.get("benchmark")
                speed=f"{perf['latency_p95_ms']:.3f}" if perf else "—"
                lines.append(f"| {r['id']} | {model_name(r)} | {score:.6f} | {alternate} | {len(r['primary'])} | {speed} |")
            if task in winners:
                winner=winners[task]
                lines += ["",f"Escolha de validação **{model_name(winner)}**, ID {winner['id']}. "
                          f"Paridade do bundle otimizado {winner.get('bundle',{}).get('parity')}. "
                          "A receita integral, os folds e os benchmarks estão em runs/etapa5a/finalistas.json."]
    lines += ["","## Instruções para a Etapa 5B","",
              "A decisão em runs/etapa5a/decisao-validacao.json contém hashes do estimador, manifesto, receita e limiar. "
              "O arquivo finalistas.json mantém os resultados de confirmação e os caminhos. Se disponível, a decisão da Etapa 4 permanece como fallback integral.",
              "",
              "Execute a avaliação apenas depois de conferir o congelamento. O comando verifica hashes e usa as partições oficiais só para predição.",
              "",
              "    cd /media/ssd/trabFinalIAM/PGAD",
              "    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv-2070/bin/python -m pgad.etapa5.release evaluate",
              "",
              "Após a avaliação, gere os materiais em entrega-etapa5b.",
              "",
              "    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv-2070/bin/python -m pgad.etapa5.release materials",
              "",
              "Na Etapa 5B, revise os rótulos de F1 e os textos sobre o corte do modelo. Verifique o notebook extraído, "
              "o PPTX, os filtros do dashboard e a atualização do guia com as métricas oficiais. Os artefatos das Etapas 3 e 4 ficam em seus caminhos originais.",
              ""]
    with atomic(REPORT,"w") as output:
        output.write("\n".join(lines))


def consolidate(queue):
    if DECISION.exists() and (ROOT/"finalistas.json").exists() and REPORT.exists():
        return
    ranking=tables(queue)
    text_report(queue,ranking)
    details=candidates(queue,ranking)
    text_report(queue,ranking,details)
    winners=select(details)
    decision=sealed_out(winners)
    save_json(ROOT/"finalistas.json",dict(details=details,winners=winners,queue=queue.counts()))
    text_report(queue,ranking,details,winners)
    save_json(DECISION,decision)
    print("Consolidação gravada",p.now().isoformat(),flush=True)


def evaluate():
    import optuna
    from ..experiment import final, study_for
    from ..report import report

    decision=p.read(DECISION)
    for task,choice in decision["tasks"].items():
        if choice.get("keep"):
            continue
        root=ROOT/task
        frozen=choice["frozen"]
        family=frozen["family"]
        recipe=root/"confirmation"/f"{family}.json"
        dest=root/"models"/f"{family}.pkl"
        if (file_hash(dest)!=frozen["model_sha256"] or file_hash(recipe)!=choice["recipe_sha256"]
            or key(p.read(root/"manifest.json"))!=frozen["manifest"]):
            raise ValueError(f"Artefato congelado divergente: {task}")
        cfg=load("unrestricted",dict(p.worker.CFG,device="cpu"))
        train=environment(root,task,cfg)
        parts=partition(task,final=True)
        final(root,task,cfg,parts)
        historical=p.OLD/task
        for name in ("references","final_baseline"):
            if not (root/name).exists():
                (root/name).symlink_to(historical/name,target_is_directory=True)
        baseline=p.read(historical/"references"/(choice["baseline"]+".json"))
        spec=baseline["spec"]
        seed=baseline["seeds"][0]["seed"]
        p.link_cache(task,spec,seed,"primary",p.cache_dir(p.OLD,task,spec,seed))
        variant=p.read(recipe)["variants"]["confirmed"]
        window=variant["spec"].get("window",1) if variant["spec"]["view"] in {"temporal","sequence"} else 1
        bench_path=root/"preliminary-benchmark.json"
        bench=p.read(bench_path) if bench_path.exists() else measured(dest,train,task,window)
        save_json(root/"final/deployment_benchmark.json",bench)
        if not (root/"leaderboard.json").exists():
            save_json(root/"leaderboard.json",[dict(bench,family=family,view=variant["spec"]["view"],
                      selection_loss=-variant["score_mean"],seed_sd=variant["score_std"],pareto=True)])
        study=study_for(root,family,cfg)
        if not study.trials:
            study.add_trial(optuna.trial.create_trial(value=variant["score_mean"],
                                                      user_attrs={"spec":variant["spec"]}))
        report(root,task,train,cfg)
        print(f"{task} avaliado com {family}",flush=True)


def materials():
    """Optional 5B action, after the sealed evaluation."""
    from datetime import datetime
    from ..last import finalize as previous
    from materiais import resultados

    decision=p.read(DECISION)
    for task,choice in decision["tasks"].items():
        if not (HOME/"runs"/choice["run"]/task/"final/metrics.json").exists():
            raise ValueError(f"Execute a avaliação selada de {task} primeiro")
    previous.RELEASE=HOME/"entrega-etapa5b"
    previous.DECISION=DECISION
    compile_original=resultados.compile_results
    chosen_original=resultados.chosen

    def chosen(result):
        if result["run"]=="etapa5a" and "etapa5a" not in result["studies"]:
            task=next(t for t,c in decision["tasks"].items()
                      if c["run"]=="etapa5a" and c["frozen"]["family"]==result["winner"])
            return resultados.study(ROOT/task)
        return chosen_original(result)

    def compile_release(path):
        full=compile_original(path)
        for task,item in full["tasks"].items():
            if item["run"]=="etapa5a":
                item["studies"]["etapa5a"]=resultados.study(ROOT/task)
        return full

    resultados.chosen=chosen
    resultados.compile_results=compile_release
    original_guide=previous.guide

    def guide(*args):
        target=previous.RELEASE/"GUIA_DE_ESTUDO.md"
        target.write_text((HOME/"entrega-etapa4/GUIA_DE_ESTUDO.md").read_text()+
                          chr(10)+"## Atualização Etapa 5B"+chr(10)+
                          "Consulte ETAPA5A_RESULTADOS.md e os resultados congelados da Etapa 5B para as receitas, "
                          "os limiares e as medições atuais. Os números anteriores neste guia identificam a Etapa 4."+chr(10))

    previous.guide=guide
    try:
        previous.materialize(decision,p.read(p.OLD/"logistica-diagnostico.json"),
                             datetime(2026,12,6,18,tzinfo=p.TZ))
    finally:
        previous.guide=original_guide
        resultados.chosen=chosen_original
        resultados.compile_results=compile_original


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("evaluate","materials"))
    args=parser.parse_args()
    if args.action=="evaluate":
        evaluate()
    else:
        materials()
