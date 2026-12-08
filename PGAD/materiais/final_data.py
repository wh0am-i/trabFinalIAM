"""Assemble the final academic record from immutable earlier and frozen current evidence."""

from shutil import copy2, copytree, ignore_patterns
from datetime import datetime

import numpy as np
import pandas as pd

from pgad.data import HOME, TARGET, partition
from pgad.etapa5 import protocol as p
from pgad.etapa6.search import locate
from pgad.evaluate import metrics
from pgad.experiment import file_hash
from pgad.io import key, save_json
from .resultados import read


FINAL = HOME / "entrega-final"
PREVIOUS = HOME / "entrega-etapa5b"
ROOT = HOME / "runs/etapa6"
REPORTS = FINAL / "reports"
NOTEBOOKS = FINAL / "notebooks"
RESOURCES = NOTEBOOKS / "recursos"
PARTS = ("academic_blocks", "official_earlier", "official_later")
AXES = ("occupancy", "ccpp")


def write_oof(task, spec, directory):
    dev = partition(task)
    records = p.records(locate(task,spec,42))
    table = pd.concat([pd.DataFrame(dict(row=dev.index[b["position"]], target=b["target"],
                                        prediction=np.asarray(b["prediction"],dtype=float),fold=b["fold"]))
                       for b in records])
    table.to_csv(directory/"winner_validation.csv",index=False)


def phase(task, item, choice, row):
    source = ROOT/task
    normalized = []
    for seed in (42,137,913):
        blocks=p.records(locate(task,row["spec"],seed))
        y=p.flatten(blocks,"target")
        cut=row["parts"][str(seed)]["cut"]
        normalized.append(dict(seed=seed,threshold=cut,score=row["parts"][str(seed)]["score"],
            metrics={cond:metrics(task,y,p.flatten(blocks,cond),cut) for cond in ("prediction","noise","drift")}))
    family=choice["frozen"]["family"]
    variant=dict(spec=row["spec"],seeds=normalized,score_mean=row["primary"],score_std=row["seed_sd"])
    board=[dict(row["benchmark"],family=family,view=row["spec"]["view"],selection_loss=-row["primary"],
                seed_sd=row["seed_sd"],pareto=True)]
    item["studies"]["etapa6"]=dict(board=board, confirmation={
        family:dict(selected="confirmed",variants={"confirmed":variant})},trials=[],manifest=read(source/"manifest.json"))


def exposure_profile():
    data={"development":partition("occupancy"), **partition("occupancy",final=True)}
    result={}
    for name, frame in data.items():
        result[name]=dict(n=len(frame),positive=int(frame.Occupancy.sum()),prevalence=float(frame.Occupancy.mean()),
                          start=frame.date.iloc[0].isoformat(),end=frame.date.iloc[-1].isoformat(),
                          medians={str(y):{c:float(t[c].median()) for c in ("Light","CO2","Temperature","Humidity")}
                                   for y,t in frame.groupby("Occupancy")})
    return result


def probability_profile(cut, prior_cut):
    """Describe post-freeze score behavior, without refitting or recalibrating."""
    result={}
    for name,frame in partition("occupancy",final=True).items():
        versions={}
        for version, directory, threshold in (
            ("5B",PREVIOUS/"notebooks/recursos",prior_cut),("Final",RESOURCES,cut),
        ):
            csv=pd.read_csv(directory/"occupancy"/(name+".csv"),float_precision="round_trip")
            assert np.array_equal(frame.index,csv.row)
            y=csv.target.to_numpy().astype(bool)
            score=csv.prediction.to_numpy()
            fp=(score>=threshold)&~y
            fn=(score<threshold)&y
            deciles=np.minimum((10*score).astype(int),9)
            ece=sum(float(np.sum(mask))/len(y)*abs(float(np.mean(score[mask])-np.mean(y[mask])))
                    for d in range(10) if (mask:=deciles==d).any())
            versions[version]=dict(
                brier=float(np.mean((score-y)**2)),ece10=float(ece),
                positive_median=float(np.median(score[y])),negative_median=float(np.median(score[~y])),
                fp_light_median=float(frame.Light.iloc[fp].median()) if fp.any() else None,
                fp_co2_median=float(frame.CO2.iloc[fp].median()) if fp.any() else None,
                fp_count=int(fp.sum()),fn_count=int(fn.sum()),
            )
        result[name]=versions
    return result


def original_sources():
    data=HOME.parent/"data/08_reporting"
    a=pd.read_csv(data/"eixo_a_metrics.csv")
    b=pd.read_csv(data/"eixo_b_metrics.csv")
    return {"occupancy":a.drop(columns="best_params").to_dict("records"),
            "ccpp":b.drop(columns="best_params").to_dict("records")}


def material_data():
    decision=read(ROOT/"decisao-validacao.json")
    results=read(PREVIOUS/"notebooks/recursos/resultados.json")
    outcome=read(ROOT/"consolidado.json")
    official=read(ROOT/"metricas-oficiais.json")
    copytree(PREVIOUS/"notebooks/recursos",RESOURCES,dirs_exist_ok=True,ignore=ignore_patterns("__pycache__"))
    copytree(PREVIOUS/"reports/figuras",REPORTS/"figuras",dirs_exist_ok=True)
    for task in AXES:
        directory=REPORTS/"figuras"/task
        copy2(directory/"tradeoff_finalistas.png",directory/"tradeoff_etapa5a.png")
    models=FINAL/"modelos"
    models.mkdir(exist_ok=True)
    results["decision"]=decision
    prior_cut=results["tasks"]["occupancy"]["threshold"]
    stage6 = dict(outcome, decision=decision, official=official, evaluated_at={},
                  original=original_sources(), distribution=exposure_profile(),
                  inherited=results["stage5b"]["comparison"]["etapa5a"],
                  baseline_bench={task:results["tasks"][task]["deployment"] for task in AXES})
    results["stage6"]=stage6
    for task,choice in decision["tasks"].items():
        item=results["tasks"][task]
        row=outcome["winners"][task]
        frozen=choice["frozen"]
        family=frozen["family"]
        source=HOME/"runs"/choice["run"]/task
        assert file_hash(source/"models"/(family+".pkl"))==frozen["model_sha256"]
        assert file_hash(source/"confirmation"/(family+".json"))==choice["recipe_sha256"]
        assert key(read(source/"manifest.json"))==frozen["manifest"]
        copy2(source/"manifest.json",models/f"{task}-manifesto.json")
        copy2(source/"confirmation"/(family+".json"),models/f"{task}-confirmacao.json")
        copy2(source/"models"/(family+".pkl"),models/f"{task}-congelado.pkl")
        item["final"]=official[task]
        if choice["retained"]:
            copy2(PREVIOUS/"modelos"/f"{task}-exportacao-equivalente.pkl",models/f"{task}-implantacao.pkl")
        else:
            timestamp=datetime.fromtimestamp((source/"final/metrics.json").stat().st_mtime,p.TZ).isoformat()
            assert timestamp>decision["sealed_at"]
            stage6["evaluated_at"][task]=timestamp
            export_path=ROOT/"implantacao"/task/"entrega-equivalente.json"
            if export_path.exists():
                optimized=read(export_path)
                assert optimized["parent_sha256"]==frozen["model_sha256"]
                assert file_hash(HOME/optimized["path"])==optimized["sha256"]
                row["selection_benchmark"]=row["benchmark"]
                row["selection_benchmark_runs"]=row["runs"]
                row["benchmark"]=optimized["benchmark"]
                row["runs"]=optimized["runs"]
                row["post_freeze_export"]=optimized
            implementation=HOME/row.get("post_freeze_export",row)["path"]
            copy2(implementation,models/f"{task}-implantacao.pkl")
            copy2(HOME/row["reference"],models/f"{task}-referencia-inferencia.pkl")
            item.update(winner=family,run="etapa6",threshold=frozen["threshold"],deployment=row["benchmark"])
            archive=RESOURCES/task
            for part in official[task]:
                copy2(source/"final"/(part+".csv"),archive/(part+".csv"))
            write_oof(task,row["spec"],archive)
            phase(task,item,choice,row)
        if task=="ccpp":
            folder=locate(task,row["spec"],42,"group")
            folds=p.records(folder)
            item["grouped_validation"]["results"][family]=metrics(task,p.flatten(folds,"target"),p.flatten(folds),.5)
    copy2(ROOT/"decisao-validacao.json",models/"decisao-validacao.json")
    save_json(models/"perfis-e-paridade.json",stage6["winners"])
    stage6["probability_profile"]=probability_profile(results["tasks"]["occupancy"]["threshold"],prior_cut)
    source_timeline=results["stage5b"]["timeline"]
    entry=dict(source_timeline[-1])
    w=stage6["winners"]
    entry.update({"Etapa / modelo":"Etapa 6 · entrega final", "F1 de validação":w["occupancy"]["primary"],
                  "Protocolo Occupancy":"F1 nominal principal · confirmação robusta",
                  "RMSE OOF (MW)":-w["ccpp"]["primary"],
                  **{k:official["occupancy"][part]["f1"] for k,part in zip(
                      ("F1 blocos reservados","F1 UCI anterior","F1 UCI posterior"),PARTS,strict=True)},
                  "RMSE holdout (MW)":official["ccpp"]["ccpp"]["rmse"]})
    stage6["timeline"]=[*source_timeline,entry]
    save_json(RESOURCES/"resultados.json",results)
    return results
