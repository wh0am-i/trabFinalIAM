"""Build the final offline package and reexecute the notebook from its archive."""

from datetime import datetime
import os
import subprocess
from zipfile import ZipFile

import gerar_materiais as gen
from pgad.etapa5.protocol import TZ
from pgad.experiment import file_hash
from pgad.io import save_json
from . import dashboard, notebook
from .final_data import FINAL, HOME, NOTEBOOKS, REPORTS, RESOURCES, material_data
from .final_deck import SLIDES, write_deck
from .final_docs import write_docs
from .final_figures import write_figures

ARCHIVE="IAM_DesafioFinal_Dupla_MatheusCovre_PedroSartorio.zip"
NOTEBOOK="IAM_DesafioFinal_PGAD.ipynb"
AUDIT=HOME/"validation/etapa6"


def render(slides):
    office=HOME/"validation/.office/root/usr/lib"
    app=office/"libreoffice/program/soffice"
    destination=AUDIT/"render-final"
    destination.mkdir(exist_ok=True)
    env=dict(os.environ,LD_LIBRARY_PATH=f"{office}:{app.parent}")
    log=subprocess.check_output([str(app), f"-env:UserInstallation={(destination/'profile').as_uri()}",
                            "--headless","--convert-to","pdf","--outdir",str(destination),str(slides)],
                           env=env,stderr=subprocess.STDOUT,text=True,timeout=95)
    (destination/"render.log").write_text(log)
    output=destination/(slides.stem+".pdf")
    assert output.is_file() and output.stat().st_size>0
    return output


def build():
    results=material_data()
    write_figures(results)
    write_docs(results)
    dashboard.REPORTS=REPORTS
    dashboard.write_dashboard(results)
    slides=write_deck(results)
    notebook.NOTEBOOKS=NOTEBOOKS
    book=notebook.write_notebook(release5=True,final_release=True)
    pdf=render(slides)
    gen.NOTEBOOKS,gen.RESOURCES,gen.NOTEBOOK,gen.SLIDES=NOTEBOOKS,RESOURCES,book,slides
    gen.ARCHIVE=FINAL/ARCHIVE
    gen.execute(book)
    gen.package()
    directory=AUDIT/"pacote-extraido"
    directory.mkdir(exist_ok=True)
    with ZipFile(gen.ARCHIVE) as archive:
        assert archive.testzip() is None
        archive.extractall(directory)
    gen.execute(directory/NOTEBOOK)
    save_json(AUDIT/"build.json",dict(sha256=file_hash(gen.ARCHIVE),pdf=str(pdf.relative_to(HOME)),
              archived_notebook_reexecuted=True,created_at=datetime.now(TZ).isoformat()))
    print(f"Entrega final construída · {gen.ARCHIVE}",flush=True)


if __name__=="__main__":
    build()
