import pickle

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from pgad.config import load
from pgad.data import COLS, DATA, GAP, TARGET, folds, partition, smoke_subset
from pgad.evaluate import detection, metrics, pareto, threshold
from pgad.experiment import settings
from pgad.features import features, physical
from pgad.models import CLASSIC, COMPOSITE, NEURAL, fit
from pgad.synthetic import METHODS, augment


@pytest.fixture(scope="session")
def cfg():
    return load("smoke", {"batch": 40, "windows": [6], "teachers": ["extra+moe"]})


@pytest.fixture(scope="session")
def development():
    return {t: smoke_subset(t, partition(t)) for t in COLS}


@pytest.fixture(autouse=True)
def threads():
    with threadpool_limits(limits=1):
        yield


def test_workbook_equivalent_permutations():
    book = pd.ExcelFile(DATA.parent / "01_raw/ccpp/Folds5x2_pp.xlsx")
    expected = pd.read_csv(DATA / "ccpp.csv")
    assert len(book.sheet_names) == 5
    pd.testing.assert_frame_equal(book.parse(0), expected)

    def sorted_rows(frame):
        return frame.sort_values(list(frame)).reset_index(drop=True)

    for sheet in book.sheet_names[1:]:
        pd.testing.assert_frame_equal(
            sorted_rows(book.parse(sheet)), sorted_rows(expected)
        )
    assert expected.duplicated().sum() == 41


def test_protocols_and_roots():
    from pgad.data import read

    train = partition("occupancy")
    # Exercise the partition rule without reading either official test file.
    original = read("occupancy", "datatraining.csv")
    blocks = original.groupby(original.index // 120).Occupancy.mean()
    from sklearn.model_selection import train_test_split

    _, ids = train_test_split(
        blocks.index,
        test_size=0.2,
        random_state=42,
        stratify=pd.cut(blocks, [-1, 0, 0.5, 0.999, 1]),
    )
    held = original.index[np.isin(original.index // 120, ids)]
    for delta in range(-GAP, GAP + 1):
        assert not len(np.intersect1d(train.index, held + delta))
    for a, b in folds("occupancy", train, 5):
        assert train.index[b].min() - train.index[a].max() > GAP
    ccpp = partition("ccpp")
    assert len(ccpp) == 7621 and not ccpp.duplicated(COLS["ccpp"]).any()


@pytest.mark.parametrize(
    "view", ["raw", "physical", "polynomial", "nonlinear", "temporal", "sequence"]
)
def test_prefix_and_gap(view, development):
    f = development["occupancy"].iloc[:60].copy()
    x = features("occupancy", f, view, 6)
    np.testing.assert_allclose(x[:25], features("occupancy", f.iloc[:25], view, 6))
    gap = np.flatnonzero(f.date.diff().dt.total_seconds().fillna(0).to_numpy() > 90)[0]
    np.testing.assert_allclose(
        x[gap], features("occupancy", f.iloc[gap : gap + 1], view, 6)[0]
    )


def test_units():
    p = physical("ccpp", np.array([[20, 50, 1013.25, 50]]))[0]
    assert (
        1.19 < p[0] < 1.21 and 1160 < p[1] < 1180 and 38 < p[3] < 40 and p[4] == 293.15
    )


@pytest.mark.parametrize("task", COLS)
@pytest.mark.parametrize("method", sorted(METHODS | {"local+noise"}))
def test_synthesis(task, method, cfg, development, tmp_path):
    if method == "smote" and task == "ccpp":
        with pytest.raises(ValueError):
            augment(
                task,
                development[task],
                dict(method=method, view="raw", ratio=0.1),
                cfg,
                42,
                tmp_path,
            )
        return
    f = development[task].iloc[:240]
    s = dict(view="physical", ratio=0.1, method=method)
    a = augment(task, f, s, cfg, 41, tmp_path)
    assert len(a) == 264 and np.isfinite(a[COLS[task] + [TARGET[task]]]).all().all()
    if task == "occupancy":
        assert set(a.Occupancy) == {0, 1}
    b = augment(task, f, s, cfg, 41, tmp_path)
    pd.testing.assert_frame_equal(a, b)
    assert len(list(tmp_path.glob("*.npz"))) == 1
    if method == "local":
        augment(task, f.iloc[1:], s, cfg, 41, tmp_path)
        assert len(list(tmp_path.glob("*.npz"))) == 2


@pytest.mark.parametrize("task", COLS)
@pytest.mark.parametrize("name", CLASSIC + NEURAL + COMPOSITE)
def test_fit_serialize(task, name, cfg, development, tmp_path):
    if (task, name) in {("occupancy", "hybrid"), ("ccpp", "gru")}:
        pytest.skip("Architecture is task-specific")
    f = development[task].iloc[:320]
    s = settings(task, name, cfg)
    if name == "pgad":
        s.update(ratio=0.25, method="physics")
    model = fit(task, f, s, cfg, 30, tmp_path)
    sample = development[task].iloc[320:352]
    pred = model.predict(sample)
    assert pred.shape == (len(sample),) and np.isfinite(pred).all()
    if task == "occupancy":
        assert ((pred >= 0) & (pred <= 1)).all()
    np.testing.assert_allclose(
        pickle.loads(pickle.dumps(model)).predict(sample), pred, atol=1e-6
    )
    if name == "pgad":
        assert not hasattr(model, "members")
    if name == "lnn" and task == "occupancy":
        assert s["view"] == "sequence" and s["window"] > 1


def test_metrics_and_frontier():
    y = np.array([0, 1, 1, 0])
    p = np.array([0.05, 0.2, 0.8, 0.5])
    cut = threshold(y, p, 1, 3)
    assert cut == 0.2 and metrics("occupancy", y, p, cut)["cost_per_row"] == 0.25
    assert threshold(np.zeros(2), np.ones(2, dtype=np.float32), 1, 3) > 1
    f = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=4, freq="min")})
    assert detection(f, y, p, 0.5)["1"]["median_delay_seconds"] == 60
    rows = [
        dict(selection_loss=0, latency_p95_ms=1, model_bytes=10),
        dict(selection_loss=1, latency_p95_ms=2, model_bytes=10),
    ]
    pareto(rows)
    assert [r["pareto"] for r in rows] == [True, False]


@pytest.mark.parametrize("view", ["sequence", "temporal", "physical", "raw"])
def test_single_output_is_same_as_stream(view, development):
    f = development["occupancy"].iloc[:60]
    expected = features("occupancy", f, view, 6)
    for i in [0, 15, 24, 33, 59]:
        current = features(
            "occupancy", f.iloc[max(0, i - 5) : i + 1], view, 6, last_only=True
        )
        assert current.shape[0] == 1
        np.testing.assert_allclose(current[0], expected[i])


@pytest.mark.parametrize("task", COLS)
def test_local_raw_csv_identity(task):
    if task == "occupancy":
        raw = pd.read_csv(
            DATA.parent / "01_raw/occupancy/datatraining.txt", index_col=0
        )
        converted = pd.read_csv(DATA / "datatraining.csv", index_col=0)
        pd.testing.assert_frame_equal(raw, converted, check_names=False)
    else:
        official = pd.read_csv(DATA / "ccpp.csv").drop_duplicates()
        from sklearn.model_selection import train_test_split

        _, test = train_test_split(
            np.arange(len(official)), random_state=42, test_size=0.2
        )
        d = partition("ccpp", final=True)["ccpp"]
        pd.testing.assert_frame_equal(d, official.iloc[test])
