"""Read-only verification of official evidence and parity-only deployment experiments."""

import hashlib
import json
import pickle
import subprocess
import sys
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

import nbformat
import numpy as np
import pandas as pd
from PIL import Image
from pptx import Presentation

from comparar_final import snapshot
from pgad.data import HOME, TARGET, digest, partition
from pgad.evaluate import isolated_benchmark
from pgad.io import key, save_json
from pgad.last.inference import SplineTrend
from pgad.last import worker

ROOT = HOME / "runs/etapa4"
DEST = Path(__file__).resolve().parent
RELEASE = HOME / "entrega-etapa4"


def read(path):
    return json.loads(path.read_text())


def outputs():
    sealed = read(ROOT / "decisao.json")
    result = {}
    for task, choice in sealed["tasks"].items():
        run = ROOT / task
        frozen = choice["frozen"]
        assert {k:v for k,v in choice.items() if k!="selection_sha256"} == snapshot(run,task)
        assert choice["selection_sha256"] == hashlib.sha256((run/"selection.json").read_bytes()).hexdigest()
        original = run / "models" / (frozen["family"]+".pkl")
        with original.open("rb") as stream:
            bundle = pickle.load(stream)
        assert bundle.threshold == frozen["threshold"]
        config = read(run/"manifest.json")
        dev = partition(task,gap=config["config"]["gap"])
        assert config["partition"] == digest(dev)
        selection=read(run/"selection.json")["selection"]
        for seed in worker.SEEDS:
            records=worker.read_folds(task,selection["spec"],seed,"primary")
            assert len(records)==5
            observed=worker.summarize(task,records)
            expected=selection["observations"][worker.SEEDS.index(seed)]
            assert abs(observed["score"] - expected["score"]) < 1e-12
        alt=worker.read_folds(task,selection["spec"],42,"alternate" if task=="occupancy" else "group")
        assert len(alt)==(4 if task=="occupancy" else 5)
        assert abs(worker.summarize(task,alt)["score"] - selection["alternate"]["score"]) < 1e-12
        localized=deepcopy(bundle)
        if task=="occupancy":
            assert np.array_equal(bundle.weights,np.array([0.,1.]))
            localized=localized.members[1]
            localized.threshold=frozen["threshold"]
        else:
            for member in localized.members:
                predictor=member.predictor
                predictor.trend=SplineTrend.from_pipeline(predictor.trend)
        check_path=DEST/f"{task}-equivalente.pkl"
        with check_path.open("wb") as output:
            pickle.dump(localized,output,protocol=5)
        saved=read(run/"final/metrics.json")["results"]
        parts=partition(task,final=True)
        tests={"development":dev,**parts}
        comparisons={}
        for name,frame in tests.items():
            p=bundle.predict(frame)
            q=localized.predict(frame)
            np.testing.assert_allclose(p,q,atol=1e-12,rtol=1e-12)
            comparisons[name]=float(np.max(np.abs(p-q)))
            if name!="development":
                csv=pd.read_csv(run/"final"/(name+".csv"),float_precision="round_trip")
                np.testing.assert_array_equal(frame.index,csv.row)
                np.testing.assert_array_equal(frame[TARGET[task]],csv.target)
                np.testing.assert_allclose(p,csv.prediction,atol=1e-12,rtol=1e-12)
                metrics=worker.metrics(task,csv.target.to_numpy(),csv.prediction.to_numpy(),frozen["threshold"])
                for k,v in metrics.items():
                    np.testing.assert_allclose(v,saved[name][k],atol=1e-12,rtol=1e-12)
            if task=="occupancy":
                np.testing.assert_array_equal(bundle.decide(frame),localized.decide(frame))
            for index in (0,len(frame)//2,len(frame)-1):
                np.testing.assert_allclose(q[index],localized.predict(frame.iloc[index:index+1],True)[0],atol=1e-12,rtol=1e-12)
        assert not set(dev.index)&set(parts["academic_blocks" if task=="occupancy" else "ccpp"].index)
        for name in saved:
            assert (run/"final"/(name+".csv")).stat().st_mtime>=datetime.fromisoformat(sealed["sealed_at"]).timestamp()
        stored=read(run/"final/deployment_benchmark.json")
        assert stored["model_bytes"]==original.stat().st_size and stored["repetitions"]==512
        benches=[]
        for path in (original,check_path,check_path,original):
            benches.append(isolated_benchmark(path,dev,1,512))
        extra={}
        if task=="ccpp":
            old = pd.read_csv(HOME/"runs/etapa3/ccpp/final/ccpp.csv",float_precision="round_trip")
            new = pd.read_csv(run/"final/ccpp.csv",float_precision="round_trip")
            np.testing.assert_array_equal(new.row,old.row)
            np.testing.assert_array_equal(new.target,old.target)
            squared = np.column_stack(((new.target-new.prediction)**2,(old.target-old.prediction)**2))
            rng=np.random.default_rng(606)
            delta=[]
            for _ in range(40):
                indices=rng.integers(len(new),size=(250,len(new)))
                errs=np.sqrt(squared[indices].mean(axis=1))
                delta.extend(errs[:,0]-errs[:,1])
            extra["paired_iid_bootstrap_rmse_difference_95"]=np.quantile(delta,[.025,.975]).tolist()
            extra["vacuum_experts"]=len(bundle.members[0].predictor.local.experts)
        else:
            extra["model_n_features"]=int(bundle.members[1].scaler.n_features_in_)
            extra["tree_counts"]=[bundle.members[0].model.get_booster().num_boosted_rounds(),
                                  bundle.members[1].model.tree_count_]
            train,blend=__import__("pgad.models",fromlist=["teacher_split"]).teacher_split(dev,30)
            extra["stack_internal_splits"]=[len(train),len(blend)]
            extra["oof_nominal_cost_at_frozen_cut"]=selection["observations"][0]["metrics"]["prediction"]["cost_per_row"]
            curve=pd.read_csv(run/"report/threshold_validation.csv")
            extra["oof_nominal_min_cost_grid"]=float(curve.cost.min())
        result[task]=dict(official=saved,files_match=True,hashes_match=True,
                     bundle_weights=bundle.weights.tolist(), archived_benchmark=stored,
                     reread_p95=[b["latency_p95_ms"] for b in benches],
                     original_size=original.stat().st_size,equivalent_size=check_path.stat().st_size,
                     parity_max_abs=comparisons,**extra)
        print(task, result[task]["reread_p95"],comparisons,extra,flush=True)
    save_json(DEST/"dados-verificados.json",result)


def artifacts():
    verification=read(RELEASE/"verificacao.json")
    zip_path=RELEASE/"IAM_DesafioFinal_Dupla_MatheusCovre_PedroSartorio.zip"
    assert hashlib.sha256(zip_path.read_bytes()).hexdigest()==verification["zip_sha256"]
    notebook=RELEASE/"notebooks/IAM_DesafioFinal_PGAD.ipynb"
    pptx=RELEASE/"reports/IAM_DesafioFinal_Apresentacao_PGAD.pptx"
    with ZipFile(zip_path) as archive:
        assert archive.testzip() is None
        for p in (notebook,pptx):
            assert archive.read(p.name)==p.read_bytes()
        print("ZIP",len(archive.namelist()),"entradas verificadas",flush=True)
    for path in (notebook,RELEASE/"verificacao"/notebook.name):
        doc=nbformat.read(path,as_version=4)
        nbformat.validate(doc)
        cells=[c for c in doc.cells if c.cell_type=="code"]
        run=[c for c in cells if c.execution_count]
        assert len(run)==len(cells) and all(o.output_type!="error" for c in cells for o in c.outputs)
        assert len([line for c in doc.cells if c.cell_type=="markdown"
                    for line in c.source.splitlines() if line.startswith(tuple(f"## {i}." for i in range(1,8)))])==7
        print(path.relative_to(RELEASE),len(cells),"células de código executadas, 7 seções",flush=True)
    slides=Presentation(pptx)
    assert len(slides.slides)==23
    pdf=RELEASE/"verificacao-pptx"/(pptx.stem+".pdf")
    assert any(line.split()[-1]=="23" for line in subprocess.check_output(
        ["pdfinfo",str(pdf)],text=True).splitlines() if line.startswith("Pages:"))
    durations=[s.notes_slide.notes_text_frame.text.splitlines()[0].split(" · ")[1] for s in list(slides.slides)[:18]]
    assert sum(60*int(t[0])+int(t[1]) for a in durations for t in [a.split(":")])==900
    figs=list((RELEASE/"reports/figuras").rglob("*.png"))
    assert figs
    for f in figs:
        with Image.open(f) as image: image.verify()
    print("23 slides renderizados, 15 minutos de notas, ",len(figs),"gráficos PNG íntegros",flush=True)
    assert (RELEASE/"GUIA_DE_ESTUDO.md").read_text()==(HOME/"GUIA_DE_ESTUDO.md").read_text()
    print("Guia e documentação presentes",flush=True)


if __name__=="__main__":
    outputs()
    artifacts()
