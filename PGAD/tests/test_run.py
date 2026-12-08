import json

import pytest

from pgad import experiment as lab
from pgad.config import load


def test_interrupt_resume_confirm_final(tmp_path, monkeypatch):
    cfg = load(
        "smoke",
        dict(
            models=["linear"],
            trials=3,
            seeds=[42, 13],
            ratios=[0.1],
            views=["raw"],
            methods=["physics"],
            temporal_models=[],
        ),
    )
    run = tmp_path / "run"
    run.mkdir()
    task = "ccpp"
    frame = lab.environment(run, task, cfg)
    monkeypatch.setattr(lab, "HOME", tmp_path)
    orig = lab.fit
    attempted = 0

    def interrupt(*args, **kwargs):
        nonlocal attempted
        attempted += 1
        if attempted == 2:
            raise KeyboardInterrupt()
        return orig(*args, **kwargs)

    monkeypatch.setattr(lab, "fit", interrupt)
    with pytest.raises(KeyboardInterrupt):
        lab.search(run, task, frame, cfg)
    first = list((run / "folds").glob("*/fold-*.npz"))
    assert len(first) == 1
    stamp = first[0].stat().st_mtime_ns
    monkeypatch.setattr(lab, "fit", orig)
    assert lab.search(run, task, frame, cfg)
    assert len(lab.study_for(run, "linear", cfg).trials) == 3
    assert first[0].stat().st_mtime_ns == stamp
    lab.confirm(run, task, frame, cfg)
    with pytest.raises(ValueError, match="Smoke"):
        lab.final(run, task, cfg)
    # End-to-end final path on development-only fixture. Never open the actual holdout.
    lab.final(run, task, cfg, {"fixture": frame.iloc[:16]})
    p = run / "final/metrics.json"
    assert json.loads(p.read_text())["results"]["fixture"]["rmse"] >= 0
    stamp = p.stat().st_mtime_ns
    lab.final(run, task, cfg, {"fixture": frame.iloc[:16]})
    assert p.stat().st_mtime_ns == stamp
    with pytest.raises(ValueError, match="changed"):
        lab.environment(run, task, dict(cfg, epochs=7))
