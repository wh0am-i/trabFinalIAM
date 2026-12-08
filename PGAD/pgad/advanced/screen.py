"""Parallel development-only screening with fold predictions compatible with PGAD."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ..config import load, provenance
from ..data import HOME, TARGET, digest, folds, partition
from ..evaluate import score, stressed
from ..io import atomic, key, save_json
from .models import fit_candidate


def read(path):
    return json.loads(path.read_text())


def init(task, workers, device):
    global TASK, CFG, FRAME, SPLITS, RUN, LIMITS
    TASK = task
    CFG = load("unrestricted", dict(read(HOME / f"config/etapa3-{task}.json"), device=device))
    RUN = HOME / "runs/etapa3" / task
    FRAME = partition(task, gap=CFG["gap"])
    SPLITS = [(FRAME.iloc[t], FRAME.iloc[v], v) for t, v in folds(
        task, FRAME, CFG["folds"], CFG["gap"]
    )]
    CFG["workers"] = workers
    LIMITS = threadpool_limits(limits=workers)
    global COMPATIBLE
    expected = (digest(FRAME), provenance())
    COMPATIBLE = []
    for path in sorted((HOME / "runs").glob(f"etapa2-*/{task}/manifest.json")):
        data = read(path)
        old = data["config"]
        if (data["partition"], data["environment"]) == expected and all(
            old[name] == CFG[name] for name in (
                "folds", "gap", "stress_level", "batch", "torch_threads", "gen_epochs",
                "diffusion_steps", "noise", "loader_workers", "vram_fraction"
            )
        ):
            COMPATIBLE.append(path.parent / "folds")


def candidate(spec, seed=42):
    directory = RUN / "folds" / key(dict(spec=spec, seed=seed))
    save_json(directory / "candidate.json", dict(spec=spec, seed=seed))
    pred, target = [], []
    for number, (train, val, indices) in enumerate(SPLITS):
        dest = directory / f"fold-{number}.npz"
        if not dest.exists():
            for root in COMPATIBLE:
                previous = root / directory.name / dest.name
                if previous.exists():
                    with previous.open("rb") as source, atomic(dest) as output:
                        output.write(source.read())
                    break
        if not dest.exists() and spec["model"] == "blend":
            result = blend_fold(spec, seed, number)
            with atomic(dest) as out:
                np.savez_compressed(out, **result)
        if not dest.exists():
            begin = time.perf_counter()
            model = fit_candidate(TASK, train, spec, CFG, seed + number, HOME / "datasets")
            fit_seconds = time.perf_counter() - begin
            result = dict(position=indices, fold=np.repeat(number, len(indices)),
                          target=val[TARGET[TASK]].to_numpy(), prediction=model.predict(val))
            for kind in ("noise", "drift"):
                result[kind] = model.predict(
                    stressed(TASK, val, train, seed + number, kind, CFG["stress_level"])
                )
            with atomic(dest) as out:
                np.savez_compressed(out, seconds=fit_seconds, **result)
        with np.load(dest) as stored:
            pred.append(stored["prediction"])
            target.append(stored["target"])
    return float(score(TASK, np.concatenate(target), np.concatenate(pred)))


def blend_fold(spec, seed, number):
    folders = [RUN / "folds" / key(dict(spec=s, seed=seed)) for s in spec["members"]]
    paths = [directory / f"fold-{number}.npz" for directory in folders]
    for s, path in zip(spec["members"], paths, strict=True):
        if not path.exists():
            candidate(s, seed)
    records = []
    for path in paths:
        with np.load(path) as data:
            records.append(dict(data))
    first = records[0]
    result = {name: first[name] for name in ("position", "target", "fold")}
    for other in records[1:]:
        if any(not np.array_equal(result[name], other[name]) for name in result):
            raise ValueError("Inconsistent fold membership")
    for name in ("prediction", "noise", "drift"):
        result[name] = np.column_stack([r[name] for r in records]) @ spec["weights"]
    result["seconds"] = sum(float(r["seconds"]) for r in records)
    return result


def screen(task, specs, jobs, workers, device):
    if jobs == 1:
        init(task, workers, device)
        yield from map(candidate, specs)
        return
    # Start children before importing model runtime state initialized by a parent.
    from multiprocessing import get_context
    with ProcessPoolExecutor(max_workers=jobs, mp_context=get_context("spawn"),
                             initializer=init, initargs=(task, workers, device)) as executor:
        yield from executor.map(candidate, specs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["ccpp", "occupancy"])
    parser.add_argument("plan", type=Path)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    proposed = read(args.plan)
    # Prevent concurrent workers from writing the same candidate.
    specs = list({key(s): s for s in proposed}.values())
    start = time.perf_counter()
    members = {key(member): member for spec in specs for member in spec.get("members", ())}
    if members:
        list(screen(args.task, list(members.values()), args.jobs, args.workers, args.device))
    results = []
    for index, (spec, value) in enumerate(zip(specs, screen(args.task, specs, args.jobs, args.workers, args.device), strict=True), 1):
        results.append(dict(spec=spec, score=value))
        if index % 10 == 0 or value >= max(r["score"] for r in results):
            print(f"{index}/{len(specs)} {spec['model']} {value:.6f} best={max(r['score'] for r in results):.6f}", flush=True)
    results.sort(key=lambda row: -row["score"])
    destination = HOME / "runs/etapa3" / args.task / f"{args.plan.stem}.json"
    save_json(destination, results)
    print(f"{len(results)} trials em {time.perf_counter() - start:.1f} s ({destination})", flush=True)


if __name__ == "__main__":
    main()
