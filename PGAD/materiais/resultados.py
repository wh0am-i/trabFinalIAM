"""Compile measured artifacts for the notebook, dashboard and slide deck."""

from ast import literal_eval
import json
from shutil import copy2

import numpy as np
import pandas as pd

from pgad.data import DATA, HOME
from pgad.io import key

TASKS = ("occupancy", "ccpp")
NOTEBOOKS = HOME / "notebooks"
RESOURCES = NOTEBOOKS / "recursos"
REPORTS = HOME / "reports"


def read(path):
    return json.loads(path.read_text())


def records(path):
    return json.loads(pd.read_csv(path).to_json(orient="records"))


def study(path):
    history = pd.read_csv(path / "report/trials.csv")
    trials = []
    for row in history.itertuples():
        spec = literal_eval(row.user_attrs_spec)
        label = getattr(row, "user_attrs_round", None)
        label = label if pd.notna(label) else None
        seconds = pd.to_timedelta(row.duration).total_seconds() if not label and pd.notna(row.duration) else None
        trials.append(dict(family=row.family, state=row.state, number=row.number,
                           value=float(row.value) if pd.notna(row.value) else None,
                           duration_s=seconds, round=label,
                           spec=spec))
    board = read(path / "leaderboard.json")
    variants = {
        row["family"]: read(path / "confirmation" / (row["family"] + ".json"))
        for row in board
    }
    manifest = read(path / "manifest.json")
    return dict(board=board, confirmation=variants, trials=trials, manifest=manifest)


def copy_files(source, destination, filenames):
    destination.mkdir(parents=True, exist_ok=True)
    for name in filenames:
        copy2(source / name, destination / name)


def prediction_dtype(run, recipe):
    seed = recipe["seeds"][0]["seed"]
    directory = run / "folds" / key({"spec": recipe["spec"], "seed": seed})
    with np.load(directory / "fold-0.npz") as values:
        return values["prediction"].dtype


def export_predictions(source, destination, dtype):
    frame = pd.read_csv(source, float_precision="round_trip")
    # Restore the exact float32 score before widening and printing it as float64.
    frame["prediction"] = frame.prediction.astype(dtype).astype(float)
    frame.to_csv(destination, index=False)


def compile_results(decision_path=None):
    decision = read(decision_path or HOME / "runs/decisao-final.json")
    all_results = {"decision": decision, "tasks": {}}
    copy_files(DATA, RESOURCES / "dados", ["datatraining.csv", "ccpp.csv"])
    copy_files(HOME / "pgad", RESOURCES / "pgad", ["__init__.py", "data.py", "features.py"])
    copy_files(HOME.parent / "data/01_raw", RESOURCES, ["fontes.json"])
    all_results["gpu"] = {
        path.name.removesuffix("-execution.json"): read(path)
        for path in sorted((HOME / "validation").glob("*-execution.json"))
        if "etapa2" in path.name or "etapa3" in path.name or "2070-smoke" in path.name
    }
    all_results["gpu_kernel"] = (HOME / "validation/2070-kernel.log").read_text().splitlines()[0]
    for task in TASKS:
        selection = decision["tasks"][task]
        run = HOME / "runs" / selection["run"] / task
        scopes = {
            path.parent.parent.name: study(path.parent)
            for path in sorted((HOME / "runs").glob(f"etapa*/{task}/leaderboard.json"))
            if (path.parent.parent.name.startswith(("etapa2-", "etapa3", "etapa4"))
                or path.parent.parent.name == selection["run"])
        }
        final = read(run / "final/metrics.json")["results"]
        baseline = read(run / "final_baseline/metrics.json")
        all_results["tasks"][task] = dict(
            winner=selection["frozen"]["family"], run=selection["run"],
            threshold=selection["frozen"]["threshold"], studies=scopes,
            legacy=records(run / "references/comparison.csv"),
            legacy_config=read(run / "references" / (baseline["name"] + ".json")),
            baseline=baseline, final=final,
            deployment=read(run / "final/deployment_benchmark.json"),
        )
        robustness = run / "validation_robustness.json"
        if robustness.exists():
            all_results["tasks"][task]["grouped_validation"] = read(robustness)
        figures = sorted(p.name for p in (run / "report").glob("*.png")
                         if selection["run"] != "etapa5a" or p.stem not in
                         {"optuna_validation", "pareto_projection", "validation_diagnostic"})
        copy_files(run / "report", REPORTS / "figuras" / task, figures)
        archive = RESOURCES / task
        archive.mkdir(parents=True, exist_ok=True)
        item = all_results["tasks"][task]
        dtype = prediction_dtype(run, approved(item))
        legacy_dtype = prediction_dtype(run, item["legacy_config"])
        export_predictions(run / "report/winner_validation.csv", archive / "winner_validation.csv", dtype)
        for name in final:
            export_predictions(run / "final" / (name + ".csv"), archive / (name + ".csv"),
                               np.float64 if selection["run"] == "etapa5a" else dtype)
            export_predictions(run / "final_baseline" / (name + ".csv"),
                               archive / ("original_" + name + ".csv"), legacy_dtype)
    if all(item["run"] == "etapa5a" for item in all_results["tasks"].values()):
        from .etapa5b import enrich
        all_results["stage5b"] = enrich(all_results)
    with (RESOURCES / "resultados.json").open("w") as out:
        json.dump(all_results, out, ensure_ascii=False, allow_nan=False, indent=2)
    return all_results


def chosen(result):
    return result["studies"][result["run"]]


def approved(result):
    conf = chosen(result)["confirmation"][result["winner"]]
    return conf["variants"][conf["selected"]]


def pgad_ablation(result):
    for name, phase in reversed(list(result["studies"].items())):
        if "pgad" in phase["confirmation"]:
            return name, phase["confirmation"]["pgad"]["variants"]
    raise ValueError("Faltam os controles de destilação")


PARTITIONS = {
    "academic_blocks": "Blocos reservados", "official_earlier": "Oficial anterior",
    "official_later": "Oficial posterior", "ccpp": "Holdout 80/20",
}


def num(value, digits=3):
    return f"{value:,.{digits}f}".replace(",", " ").replace(".", ",")


def score_label(run):
    return {"etapa4": "F1 ponderado", "etapa5a": "F1 nominal"}.get(run, "F1 a 0,5")
