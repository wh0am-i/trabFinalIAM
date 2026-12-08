"""Development diagnostic for CCPP using groups of exact vacuum readings."""

import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from ..data import HOME, TARGET, partition
from ..evaluate import metrics
from ..io import save_json
from .finalists import device_for
from .models import fit_candidate
from .plans import baseline
from .screen import read


def main():
    task = "ccpp"
    run = HOME / "runs/etapa3/ccpp"
    winner = read(run / "frozen.json")["family"]
    confirmation = read(run / f"confirmation/{winner}.json")
    spec = confirmation["variants"][confirmation["selected"]]["spec"]
    frame = partition(task)
    cfg = read(run / "manifest.json")["config"]
    splits = list(GroupKFold(n_splits=5).split(frame, groups=frame.V))
    comparisons = {}
    for label, candidate in [
        (winner, spec),
        ("ensemble etapa2-refino", baseline(task, "etapa2-refino", "ensemble")),
    ]:
        predicted = np.empty(len(frame))
        with threadpool_limits(limits=2):
            for i, (tr, va) in enumerate(splits):
                train, valid = frame.iloc[tr], frame.iloc[va]
                if set(train.V) & set(valid.V):
                    raise ValueError("Vacuum levels must be disjoint")
                model = fit_candidate(task, train, candidate,
                                      dict(cfg, workers=2, device=device_for(candidate)),
                                      cfg["seeds"][0] + i, HOME / "datasets")
                predicted[va] = model.predict(valid)
        comparisons[label] = metrics(task, frame[TARGET[task]].to_numpy(), predicted)
        print(label, comparisons[label], flush=True)
    save_json(run / "validation_robustness.json", dict(
        method="GroupKFold de cinco folds por valor exato de V",
        distinct_levels=int(frame.V.nunique()),
        seeds=[cfg["seeds"][0]],
        results=comparisons,
    ))


if __name__ == "__main__":
    main()
