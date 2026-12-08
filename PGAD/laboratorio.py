"""Materialize a training-fold recipe without starting a search."""

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from pgad.config import load, provenance
from pgad.data import HOME, TARGET, digest, folds, partition, smoke_subset
from pgad.features import VIEWS, features
from pgad.io import atomic, key, save_json
from pgad.synthetic import augment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["ccpp", "occupancy"], required=True)
    parser.add_argument(
        "--profile",
        choices=["smoke", "standard", "extreme", "unrestricted"],
        default="smoke",
    )
    parser.add_argument("--config")
    parser.add_argument(
        "--fold",
        type=int,
        default=1,
        help="1-based validation fold; generate only its training part",
    )
    parser.add_argument("--view", choices=VIEWS, default="physical")
    parser.add_argument("--method", default="physics")
    parser.add_argument("--ratio", type=float, default=0)
    parser.add_argument("--window", type=int, default=8)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--export",
        action="store_true",
        help="Also store the feature matrix and training targets",
    )
    args = parser.parse_args()
    cfg = load(
        args.profile,
        json.loads((HOME / args.config).read_text()) if args.config else {},
    )
    if not 1 <= args.fold <= cfg["folds"] or not 1 <= args.window <= cfg["gap"] + 1:
        parser.error("Fold/window outside the configured split protocol")
    frame = partition(args.task, gap=cfg["gap"])
    if cfg["smoke"]:
        frame = smoke_subset(args.task, frame)
    indices = list(folds(args.task, frame, cfg["folds"], cfg["gap"]))[args.fold - 1][0]
    train = frame.iloc[indices]
    spec = dict(
        view=args.view, method=args.method, ratio=args.ratio, window=args.window
    )
    seed = cfg["seed"] + args.fold - 1 if args.seed is None else args.seed
    with threadpool_limits(limits=cfg["workers"]):
        augmented = augment(args.task, train, spec, cfg, seed, HOME / "datasets")
        x = features(args.task, augmented, args.view, args.window)
    meta = dict(
        task=args.task,
        fold=args.fold,
        source=cfg["source"],
        training_hash=digest(train),
        development_hash=digest(frame),
        seed=seed,
        config=cfg,
        spec=spec,
        training_rows=train.index.tolist(),
        rows_real=len(train),
        rows_synthetic=len(x) - len(train),
        shape=list(x.shape),
        environment=provenance(),
    )
    identifier = key(meta)
    dest = HOME / "datasets/versions" / identifier
    save_json(dest / "recipe.json", dict(meta, id=identifier))
    if args.export:
        with atomic(dest / "training.npz") as out:
            np.savez_compressed(
                out,
                X=x,
                y=augmented[TARGET[args.task]].to_numpy(),
                is_synthetic=np.arange(len(x)) >= len(train),
            )
    print(dest.relative_to(HOME))


if __name__ == "__main__":
    main()
