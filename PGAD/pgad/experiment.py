"""Recoverable single-writer Optuna studies and fold-level prediction checkpoints."""

import json
import pickle
import time

import numpy as np
import optuna
import pandas as pd
from optuna.trial import TrialState

from .config import provenance, spec_for
from .data import HOME, TARGET, digest, folds, partition, smoke_subset
from .evaluate import detection, metrics, pareto, score, stressed, threshold
from .io import atomic, key, save_json
from .models import fit


def environment(run, task, cfg):
    frame = partition(task, gap=cfg["gap"])
    if cfg["smoke"]:
        frame = smoke_subset(task, frame)
    manifest = dict(
        task=task,
        config=cfg,
        partition=digest(frame),
        environment=provenance(),
        folds=[
            dict(
                train=digest(frame.iloc[t]),
                validation=digest(frame.iloc[v]),
                n_train=len(t),
                n_validation=len(v),
            )
            for t, v in folds(task, frame, cfg["folds"], cfg["gap"])
        ],
    )
    path = run / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError(
            "Data, configuration, dependencies or code changed. Choose another --run."
        )
    save_json(path, manifest)
    return frame


def families(task, cfg):
    for name in cfg["models"]:
        if (name == "hybrid" and task == "occupancy") or (
            name == "gru" and task == "ccpp"
        ):
            continue
        yield name
        if task == "occupancy" and name in cfg["temporal_models"]:
            yield name + "-temporal"


def settings(task, family, cfg, trial=None, control="physical"):
    temporal = family.endswith("-temporal")
    local = dict(cfg)
    local["views"] = (
        ["temporal"] if temporal else [v for v in cfg["views"] if v != "temporal"]
    )
    name = family.removesuffix("-temporal")
    return spec_for(task, name, local, trial, "temporal" if temporal else control)


def validation(run, task, frame, s, cfg, seed, trial=None, prunable=False):
    path = run / "folds" / key(dict(spec=s, seed=seed))
    path.mkdir(parents=True, exist_ok=True)
    save_json(path / "candidate.json", dict(spec=s, seed=seed))
    parts, times = [], []
    for number, (t, v) in enumerate(folds(task, frame, cfg["folds"], cfg["gap"])):
        dest = path / f"fold-{number}.npz"
        if not dest.exists():
            train, val = frame.iloc[t], frame.iloc[v]
            start = time.perf_counter()
            fitted = fit(task, train, s, cfg, seed + number, HOME / "datasets")
            seconds = time.perf_counter() - start
            result = dict(
                position=v,
                fold=np.repeat(number, len(v)),
                target=val[TARGET[task]].to_numpy(),
                prediction=fitted.predict(val),
            )
            for kind in ("noise", "drift"):
                result[kind] = fitted.predict(
                    stressed(task, val, train, seed + number, kind, cfg["stress_level"])
                )
            with atomic(dest) as out:
                np.savez_compressed(out, seconds=seconds, **result)
        with np.load(dest) as saved:
            parts.append(
                pd.DataFrame({k: saved[k] for k in saved.files if k != "seconds"})
            )
            times.append(float(saved["seconds"]))
        if trial is not None:
            oof = pd.concat(parts)
            value = score(task, oof.target.to_numpy(), oof.prediction.to_numpy())
            if number not in trial._get_latest_trial().intermediate_values:
                trial.report(value, number)
            if prunable and number < cfg["folds"] - 1 and trial.should_prune():
                raise optuna.TrialPruned()
    return pd.concat(parts, ignore_index=True), sum(times)


def study_for(run, family, cfg):
    return optuna.create_study(
        study_name=family,
        storage=f"sqlite:///{(run / 'optuna.db').resolve()}",
        direction="maximize",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=cfg["seed"]),
        pruner=optuna.pruners.SuccessiveHalvingPruner(
            min_resource=1, reduction_factor=3
        ),
    )


def search(run, task, frame, cfg):
    deadline = (
        time.monotonic() + cfg["seconds"]
        if cfg["seconds"] is not None
        else float("inf")
    )
    for family in families(task, cfg):
        study = study_for(run, family, cfg)
        while True:
            trials = study.get_trials(deepcopy=False)
            pending = next((t for t in trials if t.state == TrialState.RUNNING), None)
            if pending is None and len(trials) >= cfg["trials"]:
                break
            if time.monotonic() >= deadline:
                return False
            trial = optuna.Trial(study, pending._trial_id) if pending else study.ask()
            # Persist proposals before fitting. Sampler seeded by trial number across restarts.
            proposals = cfg["candidates"].get(family, [])
            if "spec" in trial.user_attrs:
                spec = trial.user_attrs["spec"]
            else:
                study.sampler = optuna.samplers.TPESampler(
                    n_startup_trials=3, seed=cfg["seed"] + trial.number
                )
                control = ("raw", "physical")[min(trial.number, 1)]
                proposal_index = trial.number - 2
                if trial.number < 2:
                    spec = settings(task, family, cfg, control=control)
                    if trial.number == 1 and spec["view"] in {"sequence", "temporal"}:
                        spec["window"] = cfg["windows"][-1]
                elif proposal_index < len(proposals):
                    spec = settings(task, family, cfg)
                    changes = proposals[proposal_index]
                    if set(changes) - spec.keys() or "model" in changes:
                        raise ValueError("Invalid fixed proposal fields")
                    spec.update(changes)
                    if spec["window"] > cfg["gap"] + 1:
                        raise ValueError("Include proposed window in config.windows")
                    if family.endswith("-temporal") and spec["view"] != "temporal":
                        raise ValueError("Temporal family requires a temporal view")
                else:
                    spec = settings(task, family, cfg, trial)
                trial.set_user_attr("spec", spec)
            try:
                oof, seconds = validation(
                    run,
                    task,
                    frame,
                    spec,
                    cfg,
                    cfg["seed"],
                    trial,
                    trial.number >= 2 + len(proposals),
                )
            except optuna.TrialPruned:
                study.tell(trial, state=TrialState.PRUNED)
                print(f"{task} {family} trial {trial.number}: pruned", flush=True)
                continue
            value = score(task, oof.target.to_numpy(), oof.prediction.to_numpy())
            study.tell(trial, value)
            print(
                f"{task} {family} trial {trial.number}: {value:.6f} ({seconds:.1f}s fit)",
                flush=True,
            )
    return True


def summarize(run, task, frame, s, cfg):
    summaries = []
    for seed in cfg["seeds"]:
        oof, seconds = validation(run, task, frame, s, cfg, seed)
        y, p = oof.target.to_numpy(), oof.prediction.to_numpy()
        cut = (
            threshold(y, p, cfg["fp_cost"], cfg["fn_cost"])
            if task == "occupancy"
            else 0.5
        )
        conditions = {
            k: metrics(task, y, oof[k].to_numpy(), cut, cfg["fp_cost"], cfg["fn_cost"])
            for k in ["prediction", "noise", "drift"]
        }
        if task == "occupancy":
            # Reset events at fold boundaries as well as gaps.
            events = [
                detection(
                    frame.iloc[group.position],
                    group.target.to_numpy(),
                    group.prediction.to_numpy(),
                    cut,
                )
                for _, group in oof.groupby("fold")
            ]
        else:
            events = None
        summaries.append(
            dict(
                seed=seed,
                threshold=cut,
                score=score(task, y, p),
                metrics=conditions,
                events_by_fold=events,
                cv_train_seconds=seconds,
            )
        )
    return dict(
        spec=s,
        seeds=summaries,
        score_mean=float(np.mean([r["score"] for r in summaries])),
        score_std=float(np.std([r["score"] for r in summaries])),
    )


def confirm(run, task, frame, cfg):
    rows = []
    for family in families(task, cfg):
        study = study_for(run, family, cfg)
        if len(study.trials) < cfg["trials"] or any(
            t.state == TrialState.RUNNING for t in study.trials
        ):
            raise RuntimeError(f"Complete search before confirmation: {family}")
        best = study.best_trial.user_attrs["spec"]
        variants = {"search_winner": best}
        if best["ratio"]:
            real_trials = [
                t
                for t in study.trials
                if t.state == TrialState.COMPLETE and not t.user_attrs["spec"]["ratio"]
            ]
            variants["best_real_trial"] = max(
                real_trials, key=lambda t: t.value
            ).user_attrs["spec"]
            variants["no_synthesis"] = dict(best, ratio=0.0)
        if (
            best["view"] in {"physical", "raw", "nonlinear", "polynomial"}
            and family != "hybrid"
        ):
            variants["raw_control"] = dict(best, view="raw", ratio=0.0, monotone=False)
            variants["physical_control"] = dict(
                best, view="physical", ratio=0.0, monotone=False
            )
        if family == "pgad":
            variants["no_physics_loss"] = dict(best, physics_weight=0.0)
            variants["student_only"] = dict(
                best, model=best["student"], physics_weight=0.0
            )
            variants["teacher_only"] = dict(best, model="ensemble")
        results = {
            name: summarize(run, task, frame, s, cfg) for name, s in variants.items()
        }
        # Ablations document the components. Only the matched no-synthesis control
        # may replace the proposed configuration in this family.
        picked = "search_winner"
        for candidate in ("no_synthesis", "best_real_trial"):
            if (
                candidate in results
                and results[candidate]["score_mean"] >= results[picked]["score_mean"]
            ):
                picked = candidate
        outcome = results[picked]
        s = outcome["spec"]
        seed = cfg["seeds"][0]
        # Fixed seed chosen before confirmation. The model threshold belongs to that seed.
        dest = run / "models" / (family + ".pkl")
        info = dest.with_suffix(".json")
        if not (dest.exists() and info.exists()):
            start = time.perf_counter()
            fitted = fit(task, frame, s, cfg, seed, HOME / "datasets")
            secs = time.perf_counter() - start
            fitted.threshold = outcome["seeds"][0]["threshold"]
            window = s["window"] if s["view"] in {"temporal", "sequence"} else 1

            with atomic(dest) as out:
                pickle.dump(fitted, out, protocol=5)
            from .evaluate import isolated_benchmark

            bench = isolated_benchmark(dest, frame, window, cfg["benchmark_reps"])
            save_json(info, dict(bench, fit_seconds=secs))
        costs = json.loads(info.read_text())
        save_json(
            run / "confirmation" / (family + ".json"),
            dict(selected=picked, variants=results),
        )
        rows.append(
            dict(
                family=family,
                view=s["view"],
                selection_loss=-outcome["score_mean"],
                seed_sd=outcome["score_std"],
                threshold=outcome["seeds"][0]["threshold"],
                **costs,
            )
        )
        print(
            f"{task} {family} confirmation: {outcome['score_mean']:.6f} ({picked})",
            flush=True,
        )
    if not rows:
        raise ValueError("No eligible families")
    pareto(rows)
    for row in rows:
        row["eligible"] = all(
            cfg[limit] is None or row[field] <= cfg[limit]
            for field, limit in [
                ("latency_p95_ms", "max_p95_ms"),
                ("model_bytes", "max_model_bytes"),
            ]
        )
    rows.sort(
        key=lambda r: (
            not r["eligible"],
            r["selection_loss"],
            r["latency_p95_ms"],
            r["model_bytes"],
        )
    )
    save_json(run / "leaderboard.json", rows)
    if not rows[0]["eligible"]:
        raise ValueError(
            "No model satisfies the configured deployment budgets; see leaderboard.json"
        )
    save_json(
        run / "frozen.json",
        dict(
            family=rows[0]["family"],
            threshold=rows[0]["threshold"],
            rule="mean validation F1 at 0.5 or negative RMSE; ties p95 then bytes",
            manifest=key(json.loads((run / "manifest.json").read_text())),
            model_sha256=file_hash(run / "models" / (rows[0]["family"] + ".pkl")),
        ),
    )


def file_hash(path):
    import hashlib

    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def final(run, task, cfg, partitions=None):
    if cfg["smoke"] and partitions is None:
        raise ValueError("Smoke runs never open final test files")
    frozen = json.loads((run / "frozen.json").read_text())
    manifest = json.loads((run / "manifest.json").read_text())
    if key(manifest) != frozen["manifest"]:
        raise ValueError("Frozen manifest mismatch")
    path = run / "models" / (frozen["family"] + ".pkl")
    if file_hash(path) != frozen["model_sha256"]:
        raise ValueError("Frozen model mismatch")
    if (run / "final" / "metrics.json").exists():
        return
    with path.open("rb") as inp:
        model = pickle.load(inp)
    scores = {}
    for subset, frame in (
        partition(task, final=True) if partitions is None else partitions
    ).items():
        y, p = frame[TARGET[task]].to_numpy(), model.predict(frame)
        cut = frozen["threshold"]
        scores[subset] = metrics(task, y, p, cut, cfg["fp_cost"], cfg["fn_cost"])
        if task == "occupancy":
            scores[subset]["events"] = detection(frame, y, p, cut)
        df = pd.DataFrame(dict(row=frame.index, target=y, prediction=p))
        if task == "ccpp":
            df["residual_mw"] = y - p
        with atomic(run / "final" / (subset + ".csv"), "w") as out:
            df.to_csv(out, index=False)
    save_json(run / "final" / "metrics.json", dict(frozen=frozen, results=scores))
