"""Audit frozen model hashes, published predictions and notebook outputs."""

import pickle
from zipfile import ZipFile

import nbformat
import numpy as np
import pandas as pd
from pptx import Presentation

from comparar_final import DECISION, read, snapshot
from pgad.data import HOME, TARGET, partition
from pgad.evaluate import metrics


def main():
    decision = read(DECISION)
    for task, choice in decision["tasks"].items():
        run = HOME / "runs" / choice["run"] / task
        assert snapshot(run, task) == choice
        frozen = choice["frozen"]
        with (run / "models" / (frozen["family"] + ".pkl")).open("rb") as source:
            model = pickle.load(source)
        for name, data in partition(task, final=True).items():
            path = run / "final" / (name + ".csv")
            output = pd.read_csv(path, float_precision="round_trip")
            assert np.array_equal(output.row, data.index)
            assert np.array_equal(output.target, data[TARGET[task]])
            np.testing.assert_allclose(output.prediction, model.predict(data), rtol=1e-12, atol=1e-12)
            expected = read(run / "final/metrics.json")["results"][name]
            actual = metrics(task, output.target.to_numpy(), output.prediction.to_numpy(), frozen["threshold"])
            for field, value in actual.items():
                np.testing.assert_allclose(value, expected[field], rtol=1e-12, atol=1e-12)
            for last in (4, 8, 29, len(data) - 1):
                stop = last + 1
                small = data.iloc[max(0, stop - 30):stop]
                value = model.predict(small, last_only=True)
                np.testing.assert_allclose(value[0], output.prediction.iloc[last], rtol=1e-9, atol=1e-9)
            print(f"{task} {name}: {len(output)} previsões, métricas e inferência individual verificadas")
    original = HOME / "notebooks/IAM_DesafioFinal_PGAD.ipynb"
    extracted = HOME / "validation/etapa3-entrega-extraida" / original.name
    for path in (original, extracted):
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
        assert all(c.execution_count for c in cells) and sum(bool(c.outputs) for c in cells) >= 7
        assert all(out.output_type != "error" for cell in cells for out in cell.outputs)
        headings = [line for cell in notebook.cells if cell.cell_type == "markdown"
                    for line in cell.source.splitlines() if line.startswith(tuple(f"## {i}." for i in range(1, 8)))]
        assert len(headings) == 7
        print(f"{path.relative_to(HOME)}: {len(cells)} células executadas, {len(headings)} seções")
    pptx = HOME / "reports/IAM_DesafioFinal_Apresentacao_PGAD.pptx"
    slides = Presentation(pptx).slides
    minutes = 0
    for slide in list(slides)[:18]:
        timing = slide.notes_slide.notes_text_frame.text.splitlines()[0].split(" · ")[1]
        m, s = map(int, timing.split(":"))
        minutes += 60 * m + s
    assert minutes == 900 and len(slides) == 23
    print(f"PPTX: {len(slides)} slides, 15 minutos e 5 slides para arguição")
    pack = HOME / "IAM_DesafioFinal_Dupla_MatheusCovre_PedroSartorio.zip"
    with ZipFile(pack) as archive:
        assert archive.testzip() is None
        assert {pptx.name, original.name}.issubset(archive.namelist())
        assert all(not any(x in name for x in ("__pycache__", ".venv", ".db", "/folds/"))
                   for name in archive.namelist())
        print(f"ZIP: {len(archive.namelist())} entradas verificadas")


if __name__ == "__main__":
    main()
