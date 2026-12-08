"""Record the two validation decisions before evaluating winners and archived baselines."""

import argparse
import json
import pickle
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
from filelock import FileLock
from threadpoolctl import threadpool_limits

from pgad.config import load
from pgad.data import HOME, TARGET, partition
from pgad.evaluate import detection, isolated_benchmark, metrics
from pgad.experiment import environment, file_hash, final
from pgad.io import atomic, key, save_json
from pgad.report import report

DECISION = HOME / "runs/decisao-final.json"
LEGACY_WINNERS = {"occupancy": "MLP", "ccpp": "RandomForest"}


def read(path):
    return json.loads(path.read_text())


def snapshot(root, task):
    frozen = read(root / "frozen.json")
    if frozen["manifest"] != key(read(root / "manifest.json")):
        raise ValueError(f"Manifesto alterado: {task}")
    if frozen["model_sha256"] != file_hash(root / "models" / (frozen["family"] + ".pkl")):
        raise ValueError(f"Bundle alterado: {task}")
    result = {"run": root.parent.name, "frozen": frozen, "baseline": LEGACY_WINNERS[task]}
    extra = root / "advanced.json"
    if extra.exists():
        from pgad.advanced.finalists import signature

        supplemental = read(extra)
        if supplemental["code"] != signature():
            raise ValueError(f"Implementação suplementar alterada: {task}")
        for name, sha in supplemental["plans"].items():
            if file_hash(HOME / "config/etapa3" / name) != sha:
                raise ValueError(f"Propostas de desenvolvimento alteradas: {name}")
        result["advanced_sha256"] = file_hash(extra)
    return result


def seal(runs, rationale):
    decision = {
        "sealed_at": datetime.now(ZoneInfo("America/Sao_Paulo")).isoformat(),
        "rationale": rationale,
        "tasks": {},
    }
    for task, name in runs.items():
        run = HOME / "runs" / name / task
        if (run / "final/metrics.json").exists():
            raise ValueError(f"Avaliação final já existe em {name}/{task}")
        decision["tasks"][task] = snapshot(run, task)
    if DECISION.exists():
        raise FileExistsError(DECISION)
    save_json(DECISION, decision)


def baseline_final(run, task, frame, cfg, name, parts):
    from pgad.references import fit_reference

    dest = run / "final_baseline"
    if (dest / "metrics.json").exists():
        return
    record = read(run / "references" / (name + ".json"))
    seed_record = record["seeds"][0]
    start = time.perf_counter()
    fitted = fit_reference(task, frame, record["spec"], cfg, seed_record["seed"])
    fit_seconds = time.perf_counter() - start
    fitted.threshold = seed_record["threshold"]
    with atomic(dest / "bundle.pkl") as out:
        pickle.dump(fitted, out, protocol=5)
    bench = isolated_benchmark(dest / "bundle.pkl", frame, 1, max(cfg["benchmark_reps"], 512))
    scores = {}
    for name_part, values in parts.items():
        y = values[TARGET[task]].to_numpy()
        p = fitted.predict(values)
        scores[name_part] = metrics(task, y, p, fitted.threshold, cfg["fp_cost"], cfg["fn_cost"])
        if task == "occupancy":
            scores[name_part]["events"] = detection(values, y, p, fitted.threshold)
        with atomic(dest / (name_part + ".csv"), "w") as out:
            pd.DataFrame({"row": values.index, "target": y, "prediction": p}).to_csv(out, index=False)
    save_json(dest / "metrics.json", {
        "name": name, "threshold": fitted.threshold, "results": scores,
        "benchmark": bench, "fit_seconds": fit_seconds,
    })


def evaluate_all():
    decision = read(DECISION)
    for task, choice in decision["tasks"].items():
        run = HOME / "runs" / choice["run"] / task
        if snapshot(run, task) != choice:
            raise ValueError(f"A decisão registrada diverge do bundle: {task}")
        config = read(run / "manifest.json")["config"]
        config.pop("gap")
        cfg = load("unrestricted", config)
        with FileLock(str(run / "writer.lock"), timeout=0), threadpool_limits(limits=cfg["workers"]):
            frame = environment(run, task, cfg)
            if not (run / "references" / (choice["baseline"] + ".json")).exists():
                raise ValueError(f"Execute `references` antes de `evaluate`: {task}")
            parts = partition(task, final=True, gap=cfg["gap"])
            final(run, task, cfg, parts)
            baseline_final(run, task, frame, cfg, choice["baseline"], parts)
            bench_path = run / "final/deployment_benchmark.json"
            if not bench_path.exists():
                family = choice["frozen"]["family"]
                state = read(run / "confirmation" / (family + ".json"))
                spec = state["variants"][state["selected"]]["spec"]
                window = spec["window"] if spec["view"] in {"temporal", "sequence"} else 1
                bench = isolated_benchmark(
                    run / "models" / (family + ".pkl"), frame, window, max(cfg["benchmark_reps"], 512)
                )
                save_json(bench_path, bench)
            if "advanced_sha256" in choice:
                from pgad.advanced.finalists import report_review

                report_review(run, task, frame, cfg)
            else:
                report(run, task, frame, cfg)
            print(f"{task}: avaliação final de {choice['frozen']['family']} e {choice['baseline']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    configure = commands.add_parser("seal")
    configure.add_argument("--occupancy", required=True)
    configure.add_argument("--ccpp", required=True)
    configure.add_argument("--rationale", required=True)
    commands.add_parser("evaluate")
    args = parser.parse_args()
    if args.command == "seal":
        with FileLock(str(DECISION) + ".lock", timeout=0):
            seal({"occupancy": args.occupancy, "ccpp": args.ccpp}, args.rationale)
    else:
        evaluate_all()
