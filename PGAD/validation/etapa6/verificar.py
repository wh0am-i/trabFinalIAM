"""Independent verification of the assembled final release."""

from collections import Counter
from datetime import datetime
from pathlib import Path
import json
import pickle
import re
import subprocess
from zipfile import ZipFile

import nbformat
import numpy as np
import pandas as pd
from PIL import Image
from pptx import Presentation
from sklearn.metrics import f1_score, mean_absolute_error, r2_score, roc_auc_score

from pgad.data import HOME, partition
from pgad.experiment import file_hash
from pgad.io import key, save_json
from materiais.entrega_final import ARCHIVE, AUDIT, FINAL, NOTEBOOK, SLIDES
from materiais.resultados import num, read


def notebook(path, expected):
    book=nbformat.read(path,as_version=4)
    nbformat.validate(book)
    headings=[x for cell in book.cells if cell.cell_type=="markdown"
              for x in re.findall(r"^## ([1-7])\.",cell.source,re.MULTILINE)]
    assert headings==list("1234567")
    cells=[c for c in book.cells if c.cell_type=="code"]
    assert [c.execution_count for c in cells]==list(range(1,len(cells)+1))
    outputs=[r for c in cells for r in c.outputs]
    assert all(r.output_type!="error" for r in outputs)
    text="\n".join(str(r) for r in outputs if "image/png" not in r.get("data",{}))
    assert all(f"{x:.5f}" in text for x in expected if x is not None)
    figures=sum("image/png" in r.get("data",{}) for r in outputs)
    assert figures>=9
    return dict(sections=len(headings),code_cells=len(cells),figures=figures)


def scientific(results):
    current=results["stage6"]
    decision=current["decision"]
    assert decision==read(FINAL/"modelos/decisao-validacao.json")
    reports={}
    for task,option in decision["tasks"].items():
        stem=FINAL/"modelos"
        frozen=option["frozen"]
        report=results["tasks"][task]
        expected=current["winners"][task]
        assert report["threshold"]==frozen["threshold"]
        assert file_hash(stem/f"{task}-congelado.pkl")==frozen["model_sha256"]
        assert file_hash(stem/f"{task}-confirmacao.json")==option["recipe_sha256"]
        assert key(read(stem/f"{task}-manifesto.json"))==frozen["manifest"]
        if not option["retained"]:
            assert decision["sealed_at"]<current["evaluated_at"][task]
        else:
            assert report["final"]==current["inherited"][task]
        artifact=stem/f"{task}-implantacao.pkl"
        assert artifact.stat().st_size==report["deployment"]["model_bytes"]
        release=pickle.loads(artifact.read_bytes())
        reports[task]={}
        for part, raw in partition(task,final=True).items():
            source=FINAL/"notebooks/recursos"/task
            predictions=pd.read_csv(source/(part+".csv"),float_precision="round_trip")
            base=pd.read_csv(source/("original_"+part+".csv"))
            assert predictions.row.equals(base.row) and predictions.target.equals(base.target)
            np.testing.assert_array_equal(raw.index,predictions.row)
            y,p=predictions.target,predictions.prediction
            computed=release.predict(raw)
            np.testing.assert_allclose(computed,p,rtol=0,atol=1e-10)
            if task=="occupancy":
                label=p>=frozen["threshold"]
                np.testing.assert_array_equal(label,computed>=frozen["threshold"])
                valid=dict(f1=f1_score(y,label),roc_auc=roc_auc_score(y,p),
                           fp=int((label & (y==0)).sum()),fn=int((~label & (y==1)).sum()))
            else:
                residual=y-p
                valid=dict(rmse=np.sqrt(np.mean(residual**2)),mae=mean_absolute_error(y,p),r2=r2_score(y,p),
                           bias=residual.mean(),abs_error_p95=np.quantile(abs(residual),.95))
            for k,v in valid.items():
                np.testing.assert_allclose(v,report["final"][part][k],rtol=0,atol=1e-12)
            reports[task][part]=dict(n=len(y),**valid,export_max_delta=float(np.max(abs(computed-p))))
        if not option["retained"]:
            assert expected["benchmark"]["latency_p95_ms"]<=2
    return reports


def deck(pdf, data):
    slide=Presentation(FINAL/"reports"/SLIDES)
    count=len(slide.slides)
    timings=Counter()
    reserve=0
    for cur in slide.slides:
        note=cur.notes_slide.notes_text_frame.text
        paid=re.match(r"(Matheus|Pedro) · (\d+):(\d+)",note)
        if paid:
            who,minutes,seconds=paid.groups()
            timings[who]+=int(minutes)*60+int(seconds)
        else:
            assert note.startswith("Dupla · Reserva")
            reserve+=1
        for shape in cur.shapes:
            assert shape.left>=0 and shape.top>=0
            assert shape.left+shape.width<=slide.slide_width+3500
            assert shape.top+shape.height<=slide.slide_height+3500
    assert timings=={"Matheus":480,"Pedro":420}
    rendered=subprocess.check_output(["pdftotext","-layout",str(pdf),"-"],text=True)
    assert len([p for p in rendered.split("\f") if p.strip()])==count
    expected=[data["occupancy"][k]["f1"] for k in ("official_earlier","official_later")]
    expected.append(data["ccpp"]["ccpp"]["rmse"])
    for item in [*map(lambda x:num(x,5),expected),"0,97146","0,97933","3,53760","Random Forest","CO₂"]:
        assert item in rendered,item
    return dict(slides=count,reserve=reserve,speaking_seconds=dict(timings))


def verify_integrity():
    originals=["sha256sum","-c","PGAD/validation/raiz-antes.sha256"]
    checks=[
        (originals,HOME.parent),
        (["sha256sum","-c","validation/etapa6/etapa5b-antes.sha256"],HOME),
        (["sha256sum","-c","validation/etapa6/zips-anteriores.sha256"],HOME),
    ]
    logs=[subprocess.check_output(cmd,cwd=cwd,text=True).splitlines() for cmd,cwd in checks]
    assert all(line.endswith(": OK") for group in logs for line in group)
    dangling=[p for root in ("runs","datasets") for p in (HOME/root).rglob("*") if p.is_symlink() and not p.exists()]
    assert not dangling,dangling
    return dict(originals=len(logs[0]),fallback_5b=len(logs[1]),prior_zip=len(logs[2]),dangling_science_links=0)


def main():
    data=read(FINAL/"notebooks/recursos/resultados.json")
    output=scientific(data)
    checks=verify_integrity()
    built=read(AUDIT/"build.json")
    archive_path=FINAL/ARCHIVE
    assert built["sha256"]==file_hash(archive_path)
    assert built["archived_notebook_reexecuted"]
    with ZipFile(archive_path) as bundle:
        assert bundle.testzip() is None
        members=bundle.namelist()
        assert len(set(members))==len(members)
        assert all(not ({"..","__pycache__"}&set(Path(m).parts)) for m in members)
        assert all(Path(n).suffix not in (".pkl",".sqlite",".log",".pdf") for n in members)
        assert bundle.read(NOTEBOOK)==(FINAL/"notebooks"/NOTEBOOK).read_bytes()
        assert bundle.read(SLIDES)==(FINAL/"reports"/SLIDES).read_bytes()
    expected=[item["f1"] for p,item in output["occupancy"].items() if p!="academic_blocks"]
    expected.append(output["ccpp"]["ccpp"]["rmse"])
    checks["notebook"]=notebook(AUDIT/"pacote-extraido"/NOTEBOOK,expected)
    checks["presentation"]=deck(HOME/built["pdf"],output)
    checks["zip_members"]=len(members)
    checks["zip_sha256"]=built["sha256"]
    browser=read(AUDIT/"dashboard-qa.json")
    assert browser["views"]>=110 and browser["errors"]==[]
    checks["dashboard"]=dict(views=browser["views"], javascript_errors=0)
    plots=list((FINAL/"reports/figuras").glob("*/*.png"))
    for p in plots:
        with Image.open(p) as file:
            assert min(file.size)>=380
            file.verify()
    checks["readable_figures"]=len(plots)
    suite=re.search(r"(\d+) passed, (\d+) skipped, (\d+) warnings",(AUDIT/"pytest.log").read_text())
    assert suite and int(suite[1])>=92
    checks["tests"]=dict(passed=int(suite[1]), skipped=int(suite[2]),warnings=int(suite[3]))
    checks["cleanup"]=read(AUDIT/"limpeza.json")
    for name in ("GUIA_DE_ESTUDO.md","GUIA_DE_ARGUICAO.md","README.md","REPRODUCAO.md"):
        assert (FINAL/name).is_file()
    for name in ("ROADMAP.md","LIMPEZA.md"):
        assert (HOME/name).is_file()
    checks["official"]=output
    checks["visual_review"]=read(AUDIT/"revisao-visual.json")
    assert checks["visual_review"]["slides"]==checks["presentation"]["slides"]
    assert checks["visual_review"]["pptx_sha256"]==file_hash(FINAL/"reports"/SLIDES)
    checks["verified_at"]=datetime.now().astimezone().isoformat()
    save_json(FINAL/"verificacao.json",checks)
    print(json.dumps({k:v for k,v in checks.items() if k!="cleanup"},indent=2,ensure_ascii=False))


if __name__=="__main__":
    main()
