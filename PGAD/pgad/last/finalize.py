"""Freeze from internal evidence, evaluate once and build a separate academic package."""

import csv
import hashlib
import json
import pickle
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile
from zoneinfo import ZoneInfo

import numpy as np
import optuna

from ..config import load
from ..data import HOME, TARGET, partition
from ..evaluate import isolated_benchmark, metrics
from ..experiment import environment, file_hash, final, study_for
from ..io import atomic, key, save_json
from ..report import report
from . import plans, worker
from .models import device_for, fit_model

ROOT=worker.ROOT
RELEASE=HOME/"entrega-etapa4"
DECISION=ROOT/"decisao.json"
TZ=ZoneInfo("America/Sao_Paulo")
BUDGETS=(.1,.5,1.,2.,5.,10.)
ARCHIVE="IAM_DesafioFinal_Dupla_MatheusCovre_PedroSartorio.zip"


def fit_checked(task, frame, spec, cfg, seed):
    device=device_for(spec)
    if device=="cuda":
        import torch
        torch.cuda.set_per_process_memory_fraction(worker.CFG["vram_fraction"])
    return fit_model(task,frame,spec,dict(cfg,device=device),seed)


def candidate_count(queue, task):
    path=ROOT/f"confirm-{task}.json"
    return plans.read(path) if path.exists() else []


def specimen(row):
    return json.loads(row["spec"])


def observation(row):
    return json.loads(row["result"])


def result_id(task, spec, seed, protocol):
    return key(dict(task=task,spec=spec,seed=seed,protocol=protocol))


def confirmation(queue, task, row):
    s=specimen(row)
    primary=[row]+[queue.by_id(result_id(task,s,seed,"primary")) for seed in worker.SEEDS[1:]]
    if any(item is None or item["state"]!="complete" for item in primary):
        return None
    all_metrics=[observation(item) for item in primary]
    alternate=queue.by_id(result_id(task,s,42,"alternate" if task=="occupancy" else "group"))
    robustness=observation(alternate) if alternate and alternate["state"]=="complete" else None
    if robustness is None:
        return None
    scores=[m["score"] for m in all_metrics]
    nominal=[m["nominal"] for m in all_metrics]
    primary_score=float(np.mean(scores))
    decision_score=.8*primary_score+.2*robustness["score"] if task=="occupancy" else primary_score
    return dict(spec=s,id=row["id"],observations=all_metrics,score_mean=primary_score,
                score_std=float(np.std(scores)),nominal=float(np.mean(nominal)),
                cutoff=all_metrics[0]["cut"],decision_score=decision_score,alternate=robustness)


def model_label(item, index):
    s=item["spec"]
    return f'{s.get("family",s["model"]).removeprefix("legacy-")}-{index:02}'


def measured_bundle(task, frame, spec, cfg, path, repetitions, cut=.5):
    start=time.monotonic()
    model=fit_checked(task,frame,spec,cfg,42)
    model.threshold=cut
    with atomic(path) as out:
        pickle.dump(model,out,protocol=5)
    fit_s=time.monotonic()-start
    window=spec.get("window",1) if spec["view"] in {"sequence","temporal"} else 1
    hardware=isolated_benchmark(path,frame,window,repetitions)
    return dict(hardware,fit_seconds=fit_s)


def preview(queue):
    benchmarks={}
    cs=load("unrestricted",dict(worker.CFG,device="cpu"))
    for task in plans.TASKS:
        subset=[r for r in queue.candidates(task,limit=25) if r["device"]=="cpu"]
        if not subset:
            continue
        row=subset[0]
        cache=ROOT/"preview"/f'{task}-{row["id"][:16]}.json'
        if not cache.exists():
            dst=cache.with_suffix(".pkl")
            try:
                hardware=measured_bundle(task,partition(task),specimen(row),cs,dst,128,observation(row)["cut"])
                save_json(cache,hardware)
            finally:
                dst.unlink(missing_ok=True)
        bench=plans.read(cache)
        benchmarks[task]=dict(p95_ms=bench["latency_p95_ms"],rss_mib=bench["rss_peak_bytes"]/2**20,
                              model=specimen(row)["model"],repetitions=128)
    save_json(ROOT/"inference.json",benchmarks)


def write_confirmation(run,item, label):
    config=item["spec"]
    entry=dict(spec=config,score_mean=item["score_mean"],score_std=item["score_std"],seeds=[])
    for seed, result in zip(worker.SEEDS,item["observations"],strict=True):
        entry["seeds"].append(dict(seed=seed,threshold=result["cut"],score=result["score"],
                                   metrics=result["metrics"],cv_train_seconds=result["seconds"],
                                   folds=result["folds"],cross_calibrated=result["cross_calibrated"]))
    save_json(run/"confirmation"/f"{label}.json",dict(selected="confirmed",variants={"confirmed":entry}))


def prefer(task, champion, candidate):
    # Practical-equivalence intervals are computed from paired fold metrics.
    tolerance=.002 if task=="occupancy" else .025
    score_gap=champion["decision_score"]-candidate["decision_score"]
    if score_gap>tolerance:
        return False
    key_metric="f1" if task=="occupancy" else "rmse"
    deltas=np.array([
        v["scores"]["prediction"][key_metric]-w["scores"]["prediction"][key_metric]
        for v,w in zip(champion["observations"][0]["folds"],candidate["observations"][0]["folds"],strict=True)
    ])
    rng=np.random.default_rng(606)
    samples=deltas[rng.integers(len(deltas),size=(2048,len(deltas)))].mean(1)
    ci=np.quantile(samples,[.05,.95])
    # Fold-level bootstrap is descriptive with five dependent folds.
    within=bool(ci[0]>=-tolerance and ci[1]<=tolerance)
    if task=="ccpp":
        within=within and candidate["alternate"]["score"]>=champion["alternate"]["score"]-.15
    return within


def pareto(rows):
    keys=("selection_loss","latency_p95_ms","rss_peak_bytes","model_bytes")
    for a in rows:
        a["pareto"]=not any(all(b[k]<=a[k] for k in keys) and any(b[k]<a[k] for k in keys) for b in rows)


def stage_trials(queue,run,task,board,cfg):
    material_limit=1000
    chosen=queue.db.execute("""SELECT spec,phase,score,state FROM (
          SELECT spec,phase,score,state,ROW_NUMBER() OVER(PARTITION BY phase ORDER BY score DESC,priority) AS pos
          FROM trials WHERE task=? AND seed=42 AND protocol='primary' AND state IN ('complete','pruned')
          ) WHERE pos<=180 ORDER BY phase,pos LIMIT ?""",(task,material_limit)).fetchall()
    columns=("number","family","state","value","duration","user_attrs_spec","user_attrs_round")
    for row in board:
        study=study_for(run,row["family"],cfg)
        if not study.trials:
            spec=plans.read(run/"confirmation"/f"{row['family']}.json")["variants"]["confirmed"]["spec"]
            s=dict(spec)
            s.setdefault("method","local")
            study.add_trial(optuna.trial.create_trial(value=-row["selection_loss"],user_attrs={"spec":s}))
    return columns, chosen


def supplemental_trials(run, columns, chosen):
    stage=run/"report/trials.csv"
    with atomic(stage, "w") as stream:
        out=csv.DictWriter(stream,columns)
        out.writeheader()
        for i,row in enumerate(chosen):
            spec=dict(json.loads(row["spec"]))
            spec.setdefault("method","local")
            out.writerow(dict(number=i,family=spec.get("family",spec["model"]),state=row["state"].upper(),
                              value=row["score"],duration="",user_attrs_spec=str(spec),
                              user_attrs_round=row["phase"]))


def provenance(cfg):
    return dict(config=cfg, code={
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(Path(__file__).parent.glob("*.py"))
    })


def prepare(queue, task, deadline):
    confirmed = []
    for identifier in candidate_count(queue,task):
        row=queue.by_id(identifier)
        item=confirmation(queue,task,row)
        if item:
            confirmed.append(item)
    # A provisional leader is never promoted without confirmations.
    if not confirmed:
        return None
    cfg=load("unrestricted",dict(worker.CFG,device="cpu"))
    run=ROOT/task
    frame=environment(run,task,cfg)
    confirmed.sort(key=lambda row: -row["decision_score"])
    data=[]
    for i,item in enumerate(confirmed,1):
        if (deadline-datetime.now(TZ)).total_seconds()<360 and data:
            break
        label=model_label(item,i)
        model=run/"models"/f"{label}.pkl"
        benchpath=model.with_suffix(".json")
        try:
            if not (model.exists() and benchpath.exists()):
                bench=measured_bundle(task,frame,item["spec"],cfg,model,512,item["cutoff"])
                save_json(benchpath,bench)
            else:
                bench=plans.read(benchpath)
        except Exception as exc:
            print(f"Benchmark {task}/{label} falhou: {exc}",flush=True)
            continue
        write_confirmation(run,item,label)
        data.append((item,dict(family=label, view=item["spec"]["view"],
                               selection_loss=-item["decision_score"],seed_sd=item["score_std"],
                               threshold=item["cutoff"], eligible=True, **bench)))
    if not data:
        return None
    champion=data[0]
    equivalent=[pair for pair in data if pair is champion or prefer(task,champion[0],pair[0])]
    chosen,row=min(equivalent,key=lambda pair:(pair[1]["latency_p95_ms"],pair[1]["model_bytes"]))
    board=[r for _,r in data]
    pareto(board)
    board=[row]+[r for r in board if r is not row]
    targets={str(limit):next((r["family"] for r in sorted(board,key=lambda d:d["selection_loss"])
                               if r["latency_p95_ms"]<=limit),None) for limit in BUDGETS}
    save_json(run/"leaderboard.json",board)
    save_json(run/"deployment_budgets.json",targets)
    state=dict(family=row["family"],threshold=row["threshold"],rule="confirmação interna, equivalência e p95",
               manifest=key(plans.read(run/"manifest.json")),model_sha256=file_hash(run/"models"/f"{row['family']}.pkl"))
    save_json(run/"frozen.json",state)
    save_json(run/"selection.json",dict(winner=row["family"],budgets=targets,
              selection=chosen,finalists={r["family"]:i for i,r in data},provenance=provenance(cfg)))
    if task=="ccpp" and chosen["alternate"]:
        grouped={row["family"]:chosen["alternate"]["metrics"]["prediction"]}
        prior_group=HOME/"runs/etapa3/ccpp/validation_robustness.json"
        if prior_group.exists():
            values=plans.read(prior_group)["results"]
            grouped["ensemble etapa2-refino"]=values["ensemble etapa2-refino"]
        save_json(run/"validation_robustness.json",dict(
            method="GroupKFold de cinco folds por valor exato de V",
            distinct_levels=int(frame.V.nunique()),seeds=[42],results=grouped))
    return state


def legacy_logit():
    from sklearn.model_selection import train_test_split
    from ..data import read

    path=ROOT/"logistica-diagnostico.json"
    if path.exists():
        return plans.read(path)
    task="occupancy"
    raw=read(task,"datatraining.csv")
    train,_=train_test_split(np.arange(len(raw)),test_size=.2,random_state=42,stratify=raw.Occupancy)
    history=plans.read(HOME.parent/"data/05_model_input/eixo_a_best_params.json")
    s=dict(model="legacy-LogisticRegression",view="legacy",ratio=0,window=1,
           params=history["LogisticRegression"]["params"])
    configs=load("unrestricted",dict(worker.CFG,device="cpu"))
    model=fit_model(task,raw.iloc[train],s,configs,42)
    reestimated=fit_model(task,partition(task),s,configs,42)
    recorded=worker.read_folds(task,s,42,"primary")
    threshold=worker.choose_cut(recorded) if len(recorded)==5 else .5
    prior={}
    for name,part in partition(task,final=True).items():
        y=part.Occupancy.to_numpy()
        rebuild=reestimated.predict(part)
        prior[name]=dict(archived_fit_reproduced=metrics(task,y,model.predict(part),.5),
                         pgad_splits_fixed=metrics(task,y,rebuild,.5),
                         pgad_splits_oof=metrics(task,y,rebuild,threshold))
    res=dict(params=s["params"],split_original="80/20 estratificado por linha, seed 42",
             threshold_original=.5,threshold_pgad=threshold,published_f1={
                 "official_earlier":.97146,"official_later":.97933},results=prior)
    save_json(path,res)
    return res


def freeze(queue, deadline):
    from comparar_final import snapshot
    
    if DECISION.exists():
        return plans.read(DECISION)
    # Both decisions are assembled from validation and written before any official access.
    tasks={}
    names=[]
    for task in plans.TASKS:
        state=prepare(queue,task,deadline)
        use="etapa4" if state else "etapa3"
        task_dir=HOME/"runs"/use/task
        tasks[task]=snapshot(task_dir,task)
        if state:
            supplement=task_dir/"selection.json"
            tasks[task]["selection_sha256"]=file_hash(supplement)
        names.append(f"{task.upper()} {use}/{tasks[task]['frozen']['family']}")
    rationale=("Seleção em cinco folds e três seeds. Occupancy combina 80% da validação principal e 20% da "
               "confirmação em quatro cortes cronológicos, ambas internas e ponderadas pelos cenários. CCPP "
               "prioriza RMSE interno; grupos de vácuo informam estabilidade. Desempenhos operacionalmente "
               "equivalentes favorecem menor p95 e tamanho. Um eixo sem confirmação completa mantém a "
               "seleção da Etapa 3. " + " · ".join(names) + ".")
    data=dict(sealed_at=datetime.now(TZ).isoformat(),rationale=rationale,tasks=tasks)
    save_json(DECISION,data)
    return data


def evaluate(queue,decision):
    from comparar_final import snapshot

    for task,choice in decision["tasks"].items():
        run=HOME/"runs"/choice["run"]/task
        expected={k:v for k,v in choice.items() if k!="selection_sha256"}
        if snapshot(run,task)!=expected:
            raise ValueError(f"Artefato congelado divergente em {task}")
        if choice["run"]=="etapa3":
            continue
        if file_hash(run/"selection.json")!=choice["selection_sha256"]:
            raise ValueError(f"Seleção alterada em {task}")
        cfg=load("unrestricted",dict(worker.CFG,device="cpu"))
        frame=environment(run,task,cfg)
        board=plans.read(run/"leaderboard.json")
        previous=HOME/"runs/etapa3"/task
        # References were re-fitted on these same folds in the prior run.
        for name in ("references","final_baseline"):
            if not (run/name).exists():
                (run/name).symlink_to(previous/name,target_is_directory=True)
        baseline=plans.read(previous/"references"/(choice["baseline"]+".json"))
        src=previous/"folds"/key(dict(spec=baseline["spec"],seed=baseline["seeds"][0]["seed"]))
        dst=run/"folds"/src.name
        if not dst.exists():
            dst.symlink_to(src,target_is_directory=True)
        final(run,task,cfg,partition(task,final=True,gap=cfg["gap"]))
        save_json(run/"final/deployment_benchmark.json",plans.read(
            run/"models"/(choice["frozen"]["family"]+".json")))
        columns, rows=stage_trials(queue,run,task,board,cfg)
        report(run,task,frame,cfg)
        supplemental_trials(run,columns,rows)
    return legacy_logit()


def final_text(decision,diag):
    lines=["## Resultados congelados","",decision["rationale"],""]
    for task,choice in decision["tasks"].items():
        run=HOME/"runs"/choice["run"]/task
        previous=HOME/"runs/etapa3"/task
        current=plans.read(run/"final/metrics.json")["results"]
        old=plans.read(previous/"final/metrics.json")["results"]
        if task=="occupancy":
            baseline=diag["results"]
            lines += ["### Occupancy","",
                      "| Partição | Limiar congelado F1 | F1 Etapa 3 | FN atual | FN Etapa 3 | F1 logit reajustado, corte OOF |",
                      "|---|---:|---:|---:|---:|---:|"]
            for name,r in current.items():
                lines.append(f"| {name} | {r['f1']:.5f} | {old[name]['f1']:.5f} | {r['fn']} | {old[name]['fn']} | {baseline[name]['pgad_splits_oof']['f1']:.5f} |")
            lines += ["","A reprodução da logística no split histórico usa o corte 0,5. Os números publicados nesse protocolo estão no diagnóstico. A logística reajustada pelo PGAD usa os folds progressivos e seu próprio limiar OOF.",""]
        else:
            r=current["ccpp"]
            lines += ["### CCPP","",
                      f"Holdout com RMSE {r['rmse']:.5f} MW frente a {old['ccpp']['rmse']:.5f} MW da Etapa 3, "
                      f"MAE {r['mae']:.5f} MW e R² {r['r2']:.5f}.",""]
        if choice["run"]=="etapa4":
            sel=plans.read(run/"selection.json")
            grouped=sel["selection"]["alternate"]["metrics"]["prediction"]
            lines += ["### Confirmação e custo","",
                      f"Líder {sel['winner']}. Receita registrada em {run.relative_to(HOME)}/selection.json. "
                      "Resultados por fold, seed e cenário no mesmo arquivo.","",
                      "| Modelo | Objetivo validado | p95 (ms) | RSS (MiB) | Bundle (KiB) | Pareto |","|---|---:|---:|---:|---:|---|"]
            for r in plans.read(run/"leaderboard.json"):
                lines.append(f"| {r['family']} | {r['selection_loss']:.6f} | {r['latency_p95_ms']:.4f} | {r['rss_peak_bytes']/2**20:.1f} | {r['model_bytes']/1024:.1f} | {'sim' if r['pareto'] else '—'} |")
            lines += ["","| Orçamento p95 (ms) | Melhor elegível |","|---:|---|"]
            lines += [f"| {budget} | {label or '—'} |" for budget,label in sel["budgets"].items()]
            lines.append("")
            if task=="ccpp":
                lines += [f"Níveis de vácuo disjuntos, RMSE {grouped['rmse']:.5f} MW.", ""]
    return "\n".join(lines)


def guide(decision, diag, results):
    lines=["# Guia de estudo e arguição","",
           "A apresentação dispõe de 15 minutos, cerca de oito para Matheus e sete para Pedro. Reserve cinco minutos para a arguição.",
           "", "## Modelos congelados",""]
    for task,choice in decision["tasks"].items():
        item=results["tasks"][task]
        run=HOME/"runs"/choice["run"]/task
        rec=plans.read(run/"confirmation"/(item["winner"]+".json"))
        s=rec["variants"][rec["selected"]]["spec"]
        lines += [f"### {task.upper()}","",
                  f"Modelo {item['winner']} em {item['run']}. Visão {s['view']}. "
                  f"p95 em CPU {item['deployment']['latency_p95_ms']:.3f} ms por leitura. ",
                  "",f"Receita registrada em {run.relative_to(HOME)}/confirmation/{item['winner']}.json.",""]
        def describe(spec):
            name=spec["model"]
            if name=="archive":
                return describe(spec["spec"])
            if name in {"mix","blend"}:
                return "Combinação de previsões, com pesos " + str(spec["weights"]) + ". " + " ".join(describe(m) for m in spec["members"])
            if name=="calibrated":
                return "O calibrador aprende sobre um segmento posterior e separado dentro do treino. " + describe(spec["base"])
            return {
                "exact-vacuum":"O ajuste global estima tendência. Vizinhos corrigem o resíduo, com um especialista por V quando existe suporte local.",
                "vacuum-kernel":"Cada nível de V ajusta um pequeno kernel de Matérn aos resíduos, interpolando com o modelo geral conforme a distância.",
                "local-linear":"Uma regressão ponderada entre vizinhos calcula a previsão no entorno da leitura.",
                "cat":"Árvores CatBoost ajustadas em sequência combinam limiares de sensores e interações.",
                "xgb":"Árvores XGBoost corrigem erros sequencialmente.",
                "lgbm":"Árvores LightGBM em sequência aprendem partições de sensores.",
                "logit":"Uma combinação linear dos atributos produz um logito convertido em probabilidade.",
                "light-rule":"A regra combina nível e dinâmica da iluminância, com possível contribuição de CO₂.",
                "additive":"Splines univariadas transformam os sensores e um estimador regularizado combina os efeitos.",
                "tabm":"Várias cabeças tabulares compartilham parâmetros e suas previsões são agregadas.",
                "nca":"Uma projeção supervisionada aprende distâncias e recupera vizinhos no espaço transformado.",
            }.get(name,f"A família {name} está descrita na metodologia do notebook.")
        lines += [describe(s),""]
        for part,m in item["final"].items():
            if task=="occupancy":
                lines += [f"- {part} · F1 {m['f1']:.4f}, recall {m['recall']:.4f}, FP {m['fp']}, FN {m['fn']}."]
            else:
                lines += [f"- {part} · RMSE {m['rmse']:.4f} MW, MAE {m['mae']:.4f} MW, R² {m['r2']:.4f}."]
        lines.append("")
    lines += [
        "## Perguntas da banca","",
        "**Por que a luz pode falhar como sensor de ocupação?** Iluminação diurna, lâmpadas apagadas em horários ocupados e mudanças de escala alteram a associação com presença. CO₂ e sua dinâmica ajudam, mas ventilação e persistência também mudam o sinal.",
        "", "**Como os atributos físicos são usados?** Ocupação inclui pressão de vapor, entalpia e ponto de orvalho aproximados. Na usina, temperatura absoluta e pressões parciais permitem estimar densidade de admissão. Compare as versões físicas com controles crus na matriz de cobertura.",
        "", "**Como foi gerado dado sintético?** Interpolação, mixup, perturbação correlacionada, deriva, SMOTE, cópula, CTGAN, TVAE, difusão, reconstrução física e regiões difíceis usam somente o treino de cada fold. Séries causais usam sequências reais. Compare razões e variantes pareadas antes de atribuir o ganho à síntese.",
        "", "**Por que é possível ter AUC alta e muitos falsos negativos?** AUC mede a ordenação de escores. O recall depende da posição do limiar. No oficial posterior da Etapa 3, AUC de 0,99665 coexistiu com 406 falsos negativos.",
        "", "**Por que a logística antiga pareceu tão forte?** Ela publicou os dois períodos oficiais sob um split aleatório por linha diferente dos folds do PGAD. O diagnóstico reestima a receita histórica sob ambos os regimes e mantém os indicadores lado a lado.",
        "", "**Como interpretar RMSE e MAE?** Ambos estão em MW. RMSE dá peso maior aos erros extremos. O estudo por vácuo disjunto examina transferência a níveis sem suporte específico, enquanto o holdout primário mede interpolação na mesma planta.",
        "", "**Como foi medida a latência?** Uma leitura desde os sensores, com preprocessamento e janela causal quando aplicável, em processo CPU aquecido. RSS e bytes do arquivo medem aspectos diferentes. O sistema real ainda precisa de teste no dispositivo de implantação.",
        "", "**Onde há limitações?** Os oficiais já foram consultados historicamente. Há poucos dias e uma sala no Occupancy, além de uma planta em plena carga e cronologia não confiável no CCPP. A escolha desta rodada usou só validação interna.",
        "", "O relatório de exploração e a decisão JSON documentam as ablações, as falhas, os critérios e os candidatos que chegaram à confirmação.",
    ]
    output=RELEASE/"GUIA_DE_ESTUDO.md"
    output.write_text("\n".join(lines)+"\n")
    (HOME/"GUIA_DE_ESTUDO.md").write_text(output.read_text())


def render_slides(slides, deadline):
    import os

    root=HOME/"validation/.office/root/usr/lib"
    app=root/"libreoffice/program/soffice"
    remaining=(deadline-datetime.now(TZ)).total_seconds()
    if not app.exists() or remaining<120:
        return False
    report=RELEASE/"verificacao-pptx"
    report.mkdir(exist_ok=True)
    env=dict(os.environ,LD_LIBRARY_PATH=f"{root}:{app.parent}")
    try:
        proc=subprocess.run([str(app),f"-env:UserInstallation={(report/'profile').as_uri()}",
                             "--headless","--convert-to","pdf","--outdir",str(report),str(slides)],
                            env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                            text=True,check=True,timeout=95)
        (report/"render.log").write_text(proc.stdout)
        info=subprocess.check_output(["pdfinfo",str(report/(slides.stem+".pdf"))],text=True,timeout=10)
        return any(line.split()[1]=="23" for line in info.splitlines() if line.startswith("Pages:"))
    except (OSError,subprocess.SubprocessError) as exc:
        (report/"render.log").write_text(str(exc))
        return False


def materialize(decision,diag,deadline):
    import gerar_materiais as gen
    from materiais import apresentacao, dashboard, documentacao, figuras, notebook, resultados
    from pptx import Presentation

    out=RELEASE/"reports"
    nb=RELEASE/"notebooks"
    out.mkdir(parents=True,exist_ok=True)
    nb.mkdir(exist_ok=True)
    for module in (resultados,apresentacao,dashboard,documentacao,figuras):
        module.REPORTS=out
    resultados.NOTEBOOKS=notebook.NOTEBOOKS=gen.NOTEBOOKS=nb
    resultados.RESOURCES=gen.RESOURCES=nb/"recursos"
    gen.NOTEBOOK=nb/"IAM_DesafioFinal_PGAD.ipynb"
    gen.SLIDES=out/"IAM_DesafioFinal_Apresentacao_PGAD.pptx"
    gen.ARCHIVE=RELEASE/ARCHIVE
    results=resultados.compile_results(DECISION)
    results["legacy_logit_diagnostic"]=diag
    with atomic(resultados.RESOURCES/"resultados.json","w") as stream:
        json.dump(results,stream,ensure_ascii=False,allow_nan=False,indent=2)
    figuras.write_figures(results)
    documentacao.write_results(results)
    dashboard.write_dashboard(results)
    apresentacao.write_deck(results)
    release5 = bool(results.get("stage5b"))
    notebook.write_notebook(release5=release5)
    if release5:
        from materiais.etapa5b import write_comparison, write_guide
        write_comparison(results)
        write_guide(results)
    else:
        guide(decision,diag,results)
    gen.execute(gen.NOTEBOOK)
    assert len(Presentation(gen.SLIDES).slides)==23
    gen.package()
    extracted=False
    with ZipFile(gen.ARCHIVE) as zipfile:
        if zipfile.testzip() is not None:
            raise ValueError("CRC do ZIP inválido")
        if (deadline-datetime.now(TZ)).total_seconds()>150:
            extract=RELEASE/"verificacao"
            zipfile.extractall(extract)
            gen.execute(extract/gen.NOTEBOOK.name)
            extracted=True
    rendered=render_slides(gen.SLIDES,deadline)
    save_json(RELEASE/"verificacao.json",dict(zip_sha256=file_hash(gen.ARCHIVE),slides=23,
              executed_notebook=True,executed_extracted=extracted,rendered_slides=rendered,
              created_at=datetime.now(TZ).isoformat()))


def complete(queue,deadline):
    if RELEASE.exists() and (RELEASE/"verificacao.json").exists():
        return
    try:
        decision=freeze(queue,deadline)
        diag=evaluate(queue,decision)
        from .ablations import render
        (ROOT/"final-report.md").write_text(final_text(decision,diag)+chr(10)+render(queue))
        materialize(decision,diag,deadline)
    except Exception as exc:
        save_json(ROOT/"finalization-error.json",{"error":str(exc),"time":datetime.now(TZ).isoformat()})
        raise


if __name__=="__main__":
    from .queue import Queue
    preview(Queue(ROOT/"queue.sqlite",recover=False))
