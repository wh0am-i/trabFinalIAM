import json
import pickle

import numpy as np
import optuna
import pytest
from optuna.trial import TrialState

from pgad import experiment as lab
from pgad.config import load
from pgad.data import TARGET, folds, partition, smoke_subset
from pgad.io import key, save_json
from pgad.models import teacher_split


def test_successive_halving_checkpoints_only_observed_folds(tmp_path):
    cfg = load("smoke", {"folds": 4})
    frame = smoke_subset("ccpp", partition("ccpp"))
    study = optuna.create_study(
        direction="maximize",
        pruner=optuna.pruners.SuccessiveHalvingPruner(
            min_resource=1, reduction_factor=2
        ),
    )
    # Seed a superior first rung, then exercise pruning with actual validation fits.
    prior = study.ask()
    prior.report(0.0, 1)
    assert not prior.should_prune()
    study.tell(prior, 0.0)
    t = study.ask()
    with pytest.raises(optuna.TrialPruned):
        lab.validation(
            tmp_path,
            "ccpp",
            frame,
            lab.settings("ccpp", "linear", cfg),
            cfg,
            42,
            t,
            True,
        )
    study.tell(t, state=TrialState.PRUNED)
    assert len(list(tmp_path.glob("folds/*/fold-*.npz"))) == 2


def test_final_classification_keeps_frozen_threshold(tmp_path):
    cfg = load("smoke", {})
    frame = smoke_subset("occupancy", partition("occupancy"))
    spec = lab.settings("occupancy", "linear-temporal", cfg)
    fitted = lab.fit("occupancy", frame.iloc[:600], spec, cfg, 42, tmp_path / "cache")
    fitted.threshold = 0.72
    path = tmp_path / "models/linear-temporal.pkl"
    path.parent.mkdir()
    path.write_bytes(pickle.dumps(fitted))
    save_json(tmp_path / "manifest.json", {"fixture": True})
    save_json(
        tmp_path / "frozen.json",
        dict(
            family="linear-temporal",
            threshold=0.72,
            model_sha256=lab.file_hash(path),
            manifest=key({"fixture": True}),
        ),
    )
    sample = frame.iloc[600:]
    lab.final(tmp_path, "occupancy", cfg, {"fixture": sample})
    outcome = json.loads((tmp_path / "final/metrics.json").read_text())
    expected = fitted.decide(sample)
    assert outcome["results"]["fixture"]["tp"] == int(
        np.count_nonzero(expected & (sample[TARGET["occupancy"]] == 1))
    )
    assert "events" in outcome["results"]["fixture"]
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="model mismatch"):
        lab.final(tmp_path, "occupancy", cfg, {"fixture": sample})


@pytest.mark.parametrize("ratio", [0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 0.137])
def test_custom_and_preset_dataset_sizes(tmp_path, ratio):
    from pgad.synthetic import augment

    cfg = load("smoke", {})
    frame = partition("ccpp").iloc[:100]
    result = augment(
        "ccpp",
        frame,
        dict(method="physics+local", view="physical", ratio=ratio),
        cfg,
        42,
        tmp_path,
    )
    assert len(result) == 100 + round(100 * ratio)
    if ratio == 0:
        assert not list(tmp_path.glob("*.npz"))


def test_explicit_holdout_protected_during_search(monkeypatch):
    from pgad import data

    orig = data.read

    def development_only(task, name):
        assert name == "datatraining.csv"
        return orig(task, name)

    monkeypatch.setattr(data, "read", development_only)
    frame = data.partition("occupancy")
    assert len(frame) == 5713


def test_first_full_occupancy_fold_has_causal_teacher_with_both_classes():
    gap = 30
    dev = partition("occupancy", gap=gap)
    outer_train, outer_valid = next(folds("occupancy", dev, 5, gap))
    frame = dev.iloc[outer_train]
    nominal = int(0.65 * len(frame))
    assert frame.iloc[: nominal - gap].Occupancy.nunique() == 1
    train, blend = teacher_split(frame, gap)
    assert frame.iloc[train].Occupancy.value_counts().min() >= 32
    assert blend[0] > nominal
    assert blend[0] - train[-1] - 1 == gap
    assert outer_train[blend[-1]] < outer_valid[0]
