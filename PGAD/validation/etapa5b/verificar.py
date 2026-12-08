"""Verify deliverable files, reported metrics, and decision provenance."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import re
import subprocess
from zipfile import ZipFile

import nbformat
import numpy as np
import pandas as pd
from PIL import Image
from pptx import Presentation
from sklearn.metrics import f1_score, mean_absolute_error, r2_score, roc_auc_score

from pgad.data import HOME
from pgad.io import key, save_json

RELEASE = HOME / "entrega-etapa5b"
AUDIT = HOME / "validation/etapa5b"
NOTEBOOK = "IAM_DesafioFinal_PGAD.ipynb"
SLIDES = "IAM_DesafioFinal_Apresentacao_PGAD.pptx"
ARCHIVE = "IAM_DesafioFinal_Dupla_MatheusCovre_PedroSartorio.zip"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check_notebook(notebook):
    nbformat.validate(notebook)
    headers = [int(sec) for cell in notebook.cells if cell.cell_type == "markdown"
               for sec in re.findall(r"^## ([1-7])\.", cell.source, re.MULTILINE)]
    assert headers == list(range(1, 8))
    cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert [c.execution_count for c in cells] == list(range(1, len(cells) + 1))
    outputs = [out for cell in cells for out in cell.outputs]
    assert all(out.output_type != "error" for out in outputs)
    figures = sum("image/png" in out.get("data", {}) for out in outputs)
    assert figures == 9
    text = "\n".join(str(out) for out in outputs if "image/png" not in out.get("data", {}))
    for expected in ("0.94856", "0.90394", "2.75540", "0.97933", "2.75493"):
        assert expected in text, expected
    return dict(code_cells=len(cells), sections=len(headers), figures=figures)


def check_results(measured):
    state = measured["stage5b"]
    resources = RELEASE / "notebooks/recursos"
    decision = read(RELEASE / "modelos/decisao-validacao.json")
    assert decision == read(HOME / "runs/etapa5a/decisao-validacao.json") == measured["decision"]
    out = {}
    for task, item in measured["tasks"].items():
        choice = decision["tasks"][task]
        selection = choice["frozen"]
        assert state["sealed_at"] < state["evaluated_at"][task]
        assert digest(RELEASE / "modelos" / f"{task}-bundle-congelado.pkl") == selection["model_sha256"]
        assert digest(RELEASE / "modelos" / f"{task}-confirmacao.json") == choice["recipe_sha256"]
        assert key(read(RELEASE / "modelos" / f"{task}-manifesto.json")) == selection["manifest"]
        exp = state["exports"][task]
        assert digest(RELEASE / "modelos" / f"{task}-exportacao-equivalente.pkl") == exp["export_sha256"]
        assert exp["parent_sha256"] == selection["model_sha256"]
        out[task] = {}
        for part, recorded in item["final"].items():
            source = pd.read_csv(resources / task / (part + ".csv"), float_precision="round_trip")
            baseline = pd.read_csv(resources / task / ("original_" + part + ".csv"))
            assert source.row.equals(baseline.row) and source.target.equals(baseline.target)
            y, p = source.target, source.prediction
            if task == "occupancy":
                classes = p >= selection["threshold"]
                counts = dict(fp=int((classes & (y == 0)).sum()), fn=int((~classes & (y == 1)).sum()))
                observed = dict(f1=f1_score(y, classes), roc_auc=roc_auc_score(y, p), **counts)
            else:
                residual = y - p
                observed = dict(rmse=np.sqrt(np.mean(residual**2)), r2=r2_score(y, p),
                                mae=mean_absolute_error(y, p), bias=residual.mean(),
                                abs_error_p95=np.quantile(abs(residual), .95))
            for metric, value in observed.items():
                assert np.isclose(recorded[metric], value, atol=1e-12, rtol=0), (part, metric)
            out[task][part] = dict(n=len(source), **observed)
    return out


def check_slides():
    deck = Presentation(RELEASE / "reports" / SLIDES)
    assert len(deck.slides) == 23
    timing = Counter()
    for i, slide in enumerate(deck.slides, 1):
        notes = slide.notes_slide.notes_text_frame.text
        if i <= 18:
            name, m, s = re.match(r"(Matheus|Pedro) · (\d+):(\d+)", notes).groups()
            timing[name] += int(m) * 60 + int(s)
        else:
            assert "Dupla · Reserva" in notes
    assert timing == {"Matheus": 480, "Pedro": 420}
    pdf = RELEASE / "verificacao-pptx" / SLIDES.replace(".pptx", ".pdf")
    rendered = subprocess.check_output(["pdftotext", "-layout", str(pdf), "-"], text=True)
    for token in ("0,94856", "0,90394", "0,97146", "0,97933", "2,75540", "2,75493", "3,53760",
                  "0,726", "0,926"):
        assert token in rendered, token
    assert len([page for page in rendered.split("\f") if page.strip()]) == 23
    return dict(slides=23, speaking_seconds=dict(timing))


def main():
    verified = read(RELEASE / "verificacao.json")
    assert verified["executed_notebook"] and verified["executed_extracted"] and verified["rendered_slides"]
    a = RELEASE / ARCHIVE
    assert digest(a) == verified["zip_sha256"]
    notebook = RELEASE / "notebooks" / NOTEBOOK
    pptx = RELEASE / "reports" / SLIDES
    with ZipFile(a) as archive:
        assert archive.testzip() is None
        packaged = archive.namelist()
        assert len(packaged) == len(set(packaged))
        assert archive.read(NOTEBOOK) == notebook.read_bytes()
        assert archive.read(SLIDES) == pptx.read_bytes()
        assert all(Path(name).suffix not in (".pkl", ".sqlite") and ".." not in Path(name).parts
                   for name in packaged)
        assert check_notebook(nbformat.reads(archive.read(NOTEBOOK).decode(), as_version=4))
    extracted = check_notebook(nbformat.read(RELEASE / "verificacao" / NOTEBOOK, as_version=4))
    slides = check_slides()
    metrics = check_results(read(RELEASE / "notebooks/recursos/resultados.json"))
    plots = sorted((RELEASE / "reports/figuras").glob("*/*.png"))
    for path in plots:
        with Image.open(path) as img:
            assert min(img.size) >= 400
            img.verify()
    assert all((RELEASE / "reports/figuras" / task / "comparativo_oficial.png").is_file()
               for task in ("occupancy", "ccpp"))
    browser = read(AUDIT / "dashboard-qa.json")
    assert browser["views"] >= 100 and browser["errors"] == []
    guide = (RELEASE / "GUIA_DE_ESTUDO.md").read_text()
    assert guide.count("## ") >= 9 and guide.count("|") > 75
    for value in ("0,90394", "0,97933", "2,75540", "0,726", "0,926"):
        assert value in guide
    originals = subprocess.check_output(["sha256sum", "-c", "PGAD/validation/raiz-antes.sha256"],
                                        cwd=HOME.parent, text=True)
    assert all(line.endswith(": OK") for line in originals.splitlines())
    archives = {
        HOME / ARCHIVE: "8e7763d63eb9e757c8e89248fc9841bb468dca31679feb9bcdbe0b828f60f21b",
        HOME / "entrega-etapa4" / ARCHIVE: "1df024ab9a9078c553b4dae91bc075c9509b022477ff92cb3869b0968096bcc7",
    }
    assert all(digest(path) == expected for path, expected in archives.items())
    suite = re.search(r"(\d+) passed, (\d+) skipped, (\d+) warnings",
                      (AUDIT / "pytest.log").read_text())
    assert suite and int(suite[1]) == 92
    verified.update(archive_members=len(packaged), notebook=extracted, deck=slides,
                    official_metrics_recalculated=metrics, validated_png=len(plots),
                    dashboard_views=browser["views"], dashboard_errors=len(browser["errors"]),
                    study_guide=True, originals_verified=len(originals.splitlines()),
                    automated_tests=dict(passed=int(suite[1]), skipped=int(suite[2]), warnings=int(suite[3])),
                    preserved_archives={str(path.relative_to(HOME)): expected for path, expected in archives.items()})
    save_json(RELEASE / "verificacao.json", verified)
    print(json.dumps(verified, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
