"""Generate, execute and pack the academic submission using local measured artifacts."""

import argparse
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import nbformat
from jupyter_client import AsyncKernelManager
from nbclient import NotebookClient

from materiais.apresentacao import write_deck
from materiais.dashboard import write_dashboard
from materiais.documentacao import write_results
from materiais.figuras import write_figures
from materiais.notebook import write_notebook
from materiais.resultados import HOME, NOTEBOOKS, REPORTS, RESOURCES, compile_results

NOTEBOOK = NOTEBOOKS / "IAM_DesafioFinal_PGAD.ipynb"
SLIDES = REPORTS / "IAM_DesafioFinal_Apresentacao_PGAD.pptx"
ARCHIVE = HOME / "IAM_DesafioFinal_Dupla_MatheusCovre_PedroSartorio.zip"


def execute(path):
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MPLCONFIGDIR"] = str(HOME / ".mpl")
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    book = nbformat.read(path, as_version=4)
    with TemporaryDirectory(prefix="nb-", dir=HOME / "validation") as sockets:
        directory = Path(sockets)
        kernel = AsyncKernelManager(kernel_name="python3", transport="ipc", ip=str(directory / "k"),
                                    connection_file=str(directory / "kernel.json"))
        client = NotebookClient(book, km=kernel, timeout=180,
                                resources={"metadata": {"path": str(path.parent)}})
        client.execute(cleanup_kc=True)
    nbformat.validate(book)
    assert all(c.execution_count for c in book.cells if c.cell_type == "code")
    nbformat.write(book, path)


def package():
    book = nbformat.read(NOTEBOOK, as_version=4)
    if any(not c.execution_count for c in book.cells if c.cell_type == "code"):
        raise ValueError("Execute o notebook antes de empacotar")
    requirements = "numpy==1.26.4\npandas==2.3.3\nscikit-learn==1.6.1\nmatplotlib==3.11.2\nipykernel==7.4.0\n"
    instructions = """# Desafio Final IAM

Matheus Covre de Queiroz e Pedro Dias Sartorio

Abra IAM_DesafioFinal_PGAD.ipynb em Jupyter e execute todas as células com Python 3.12.
Mantenha a pasta recursos junto ao notebook. As dependências Python estão em requirements-notebook.txt.
A execução usa os CSVs e resultados incluídos. O notebook funciona com CPU e sem acesso a serviços externos.

A apresentação está em IAM_DesafioFinal_Apresentacao_PGAD.pptx.
Os dados de Occupancy (UCI 357) e CCPP (UCI 294) são licenciados CC BY 4.0.
As origens, autores e hashes dos arquivos originais constam no notebook e em recursos/fontes.json.
"""
    with ZipFile(ARCHIVE, "w", compression=ZIP_DEFLATED, compresslevel=6) as out:
        out.write(NOTEBOOK, NOTEBOOK.name)
        out.write(SLIDES, SLIDES.name)
        out.writestr("LEIA-ME.md", instructions)
        out.writestr("requirements-notebook.txt", requirements)
        for path in sorted(RESOURCES.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                out.write(path, path.relative_to(NOTEBOOKS))
    print(ARCHIVE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build", "execute", "zip"])
    parser.add_argument("--notebook", type=Path)
    args = parser.parse_args()
    if args.action == "build":
        results = compile_results()
        write_figures(results)
        for output in [write_results(results), write_dashboard(results), write_deck(results), write_notebook()]:
            print(output)
    elif args.action == "execute":
        execute((args.notebook or NOTEBOOK).resolve())
    else:
        package()
