"""Confirm stage-three candidates on the existing folds and write a local freeze."""

import argparse
import hashlib
import pickle
import time
from collections import defaultdict

import optuna
import pandas as pd
from filelock import FileLock
from threadpoolctl import threadpool_limits

from ..config import load
from ..data import HOME
from ..evaluate import isolated_benchmark, pareto
from ..experiment import environment, file_hash, study_for, summarize
from ..io import atomic, key, save_json
from ..report import report
from . import screen
from .models import fit_candidate
from .plans import baseline


def family(s):
    name = s["model"]
    return s["backend"] if name == "boosted" else name


def signature():
    """Protect the supplementary implementation without invalidating stage-two hashes."""
    return {
        str(path.relative_to(HOME)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (HOME / "pgad/advanced" / name for name in ("__init__.py", "kernels.py", "models.py"))
    }


def device_for(spec):
    models = {"kernel-ridge"}
    use_gpu = spec["model"] in models or any(device_for(s) == "cuda" for s in spec.get("members", []))
    return "cuda" if use_gpu else "cpu"


def hist(task):
    run = "etapa2-refino2" if task == "occupancy" else "etapa2-refino"
    choices = ["ensemble", "xgb"] if task == "occupancy" else ["ensemble", "cat", "xgb"]
    return [(n, baseline(task, run, n), HOME / "runs" / run / task) for n in choices]


def load_results(task, run):
    names = {
        "occupancy": ["triagem", "refino", "versoes"],
        "ccpp": ["triagem", "arvores", "kernels", "metrica", "especialistas", "combinacoes"],
    }[task]
    trials = defaultdict(dict)
    for name in names:
        for row in screen.read(run / f"{task}-{name}.json"):
            s = row["spec"]
            label = family(s)
            trials[label][key(s)] = dict(row, round=name)
    return {k: sorted(v.values(), key=lambda r: -r["score"]) for k, v in trials.items()}


def review(task):
    cfg = load("unrestricted", screen.read(HOME / f"config/etapa3-{task}.json"))
    run = HOME / "runs/etapa3" / task
    with FileLock(str(run / "advanced.lock"), timeout=0), threadpool_limits(limits=1):
        frame = environment(run, task, cfg)
        all_trials = load_results(task, run)
        historic = hist(task)
        scores = []
        leader = max(rows[0]["score"] for rows in all_trials.values())
        for label, ranked in all_trials.items():
            if task == "ccpp" and ranked[0]["score"] < leader - 0.14:
                export_trials(run, cfg, label, ranked)
                print(f"{task} {label}: triagem {ranked[0]['score']:.7f}; confirmação concentrada nos finalistas", flush=True)
                continue
            # Take one recipe per screening score and data regime before confirmation.
            shortlist = {}
            for row in ranked:
                s = row["spec"]
                category = (row["score"], bool(s["ratio"]))
                if category not in shortlist:
                    shortlist[category] = s
            limited = list(shortlist.values())[:(2 if label == "kernel-ridge" else 3)]
            for source_name, spec, source in historic:
                if label == family(spec) and spec not in limited:
                    limited.append(spec)
            confirmed = []
            for spec in limited:
                device = device_for(spec)
                screen.init(task, 1, device)
                for seed in cfg["seeds"]:
                    screen.candidate(spec, seed)
                values = summarize(run, task, frame, spec, cfg)
                confirmed.append(values)
                print(f"{task} {label} {values['score_mean']:.7f}", flush=True)
            # Matched real controls for shortlisted synthetic recipes share all other settings.
            for values in confirmed.copy():
                s = values["spec"]
                if s["ratio"] and not any(v["spec"] == dict(s, ratio=0) for v in confirmed):
                    control = dict(s, ratio=0)
                    for seed in cfg["seeds"]:
                        screen.candidate(control, seed)
                    confirmed.append(summarize(run, task, frame, control, cfg))
            select_and_export(run, task, frame, cfg, label, ranked, confirmed, scores)

        # Keep the stage-two winner as an explicit control with its original bundle.
        for label, spec, source in historic:
            if any(row["family"] == label for row in scores):
                continue
            screen.init(task, 1, "cpu")
            screen.candidate(spec)
            result = cached_confirmation(run, task, frame, cfg, spec)
            select_and_export(run, task, frame, cfg, label, [], [result], scores, source)

        pareto(scores)
        scores.sort(key=lambda r: (r["selection_loss"], r["latency_p95_ms"], r["model_bytes"]))
        save_json(run / "leaderboard.json", scores)
        winner = scores[0]
        save_json(run / "advanced.json", {
            "code": signature(), "plans": {
                path.name: file_hash(path) for path in sorted((HOME / "config/etapa3").glob(f"{task}-*.json"))
            }, "validation": "same five folds; confirmation seeds 42, 137, 913",
        })
        save_json(run / "frozen.json", dict(
            family=winner["family"], threshold=winner["threshold"],
            rule="mean validation F1 at 0.5 or negative RMSE; ties p95 then bytes",
            manifest=key(screen.read(run / "manifest.json")),
            model_sha256=file_hash(run / "models" / (winner["family"] + ".pkl")),
        ))
        report_review(run, task, frame, cfg)
        print(f"Congelamento local {task}: {winner['family']} {winner['selection_loss']:.7f}", flush=True)


def report_review(run, task, frame, cfg):
    report(run, task, frame, cfg)
    path = run / "report/trials.csv"
    confirmed = pd.read_csv(path)
    storage = f"sqlite:///{(run / 'optuna.db').resolve()}"
    screened = sorted(set(optuna.study.get_all_study_names(storage)) - set(confirmed.family))
    if screened:
        frames = [confirmed]
        for label in screened:
            trials = optuna.load_study(study_name=label, storage=storage).trials_dataframe()
            frames.append(trials.assign(family=label))
        pd.concat(frames, ignore_index=True).to_csv(path, index=False)


def cached_confirmation(run, task, frame, cfg, spec):
    for seed in cfg["seeds"]:
        screen.candidate(spec, seed)
    return summarize(run, task, frame, spec, cfg)


def export_trials(run, cfg, label, trials):
    study = study_for(run, label, cfg)
    existing = {key(t.user_attrs["spec"]) for t in study.trials}
    for row in trials:
        spec = dict(row["spec"])
        spec.setdefault("method", "local")
        if key(spec) not in existing:
            existing.add(key(spec))
            study.add_trial(optuna.trial.create_trial(
                value=row["score"], user_attrs={"spec": spec, "round": row["round"]},
            ))
    return study


def select_and_export(run, task, frame, cfg, label, trials, values, scores, source=None):
    study = export_trials(run, cfg, label, trials)
    if not study.trials:
        spec = values[0]["spec"]
        study.add_trial(optuna.trial.create_trial(value=values[0]["seeds"][0]["score"],
                              user_attrs={"spec": spec, "round": "comparador_reutilizado"}))
    dest = run / "models" / (label + ".pkl")
    report_path = run / "confirmation" / (label + ".json")
    max_score = max(v["score_mean"] for v in values)
    finalists = [(i, v) for i, v in enumerate(values) if v["score_mean"] == max_score]
    # Benchmark on the main thread with competitors finished, including equal-quality alternatives.
    measured = []
    for i, result in finalists:
        s = result["spec"]
        start = time.perf_counter()
        options = dict(cfg, device=device_for(s), workers=1)
        if source is not None:
            with (source / "models" / (label + ".pkl")).open("rb") as f:
                model = pickle.load(f)
            seconds = screen.read(source / "models" / (label + ".json"))["fit_seconds"]
        else:
            model = fit_candidate(task, frame, s, options, cfg["seeds"][0], HOME / "datasets")
            seconds = time.perf_counter() - start
        model.threshold = result["seeds"][0]["threshold"]
        name = run / "models" / f".{label}-{i}.pkl"
        with atomic(name) as stream:
            pickle.dump(model, stream, protocol=5)
        window = s["window"] if s["view"] in {"sequence", "temporal"} else 1
        cost = isolated_benchmark(name, frame, window, cfg["benchmark_reps"])
        cost["fit_seconds"] = seconds
        measured.append((cost["latency_p95_ms"], cost["model_bytes"], i, cost, name))
    winner = min(measured)
    _, _, i, cost, name = winner
    name.replace(dest)
    for entry in measured:
        entry[-1].unlink(missing_ok=True)
    save_json(dest.with_suffix(".json"), cost)
    name = f"confirmado_{i + 1}"
    save_json(report_path, dict(selected=name, variants={f"confirmado_{j + 1}": v for j, v in enumerate(values)}))
    result = values[i]
    scores.append(dict(family=label, view=result["spec"]["view"],
                       selection_loss=-result["score_mean"], seed_sd=result["score_std"],
                       threshold=result["seeds"][0]["threshold"], eligible=True, **cost))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["occupancy", "ccpp"])
    args = parser.parse_args()
    review(args.task)
