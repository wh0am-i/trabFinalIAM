"""Original row identities survive splitting, purging, validation and export."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, TimeSeriesSplit, train_test_split

HOME = Path(__file__).resolve().parents[1]
DATA = HOME.parent / "data/02_intermediate"
COLS = {
    "occupancy": ["Temperature", "Humidity", "Light", "CO2", "HumidityRatio"],
    "ccpp": ["AT", "V", "AP", "RH"],
}
TARGET = {"occupancy": "Occupancy", "ccpp": "PE"}
GAP = 30


def read(task, filename):
    frame = pd.read_csv(DATA / filename)
    if not np.isfinite(frame[COLS[task] + [TARGET[task]]]).all().all():
        raise ValueError(f"Missing or nonfinite values in {filename}")
    if task == "occupancy":
        frame["date"] = pd.to_datetime(frame.date)
        if not frame.date.is_monotonic_increasing or frame.date.duplicated().any():
            raise ValueError("Expected unique, ordered timestamps")
    return frame


def partition(task, final=False, gap=GAP):
    if task == "ccpp":
        frame = read(task, "ccpp.csv").drop_duplicates()
        if frame.duplicated(COLS[task]).any():
            raise ValueError(
                "Conflicting targets for one sensor tuple: group before splitting"
            )
        train, test = train_test_split(
            np.arange(len(frame)), test_size=0.2, random_state=42
        )
        # Same holdout membership as the original Kedro workflow.
        return {"ccpp": frame.iloc[test]} if final else frame.iloc[np.sort(train)]
    frame = read(task, "datatraining.csv")
    groups = np.arange(len(frame)) // 120
    prevalence = frame.groupby(groups).Occupancy.mean()
    strata = pd.cut(prevalence, [-1, 0, 0.5, 0.999, 1])
    _, chosen = train_test_split(
        prevalence.index, stratify=strata, test_size=0.2, random_state=42
    )
    holdout = np.isin(groups, chosen)
    if final:
        return {
            "academic_blocks": frame[holdout],
            "official_earlier": read(task, "datatest.csv"),
            "official_later": read(task, "datatest2.csv"),
        }
    excluded = np.convolve(holdout.astype(int), np.ones(2 * gap + 1), mode="same") > 0
    return frame[~excluded]


def folds(task, frame, count, gap=GAP):
    if task == "occupancy":
        return TimeSeriesSplit(n_splits=count, gap=gap).split(frame)
    return KFold(count, shuffle=True, random_state=84).split(frame)


def smoke_subset(task, frame):
    if task == "ccpp":
        return frame.sample(min(480, len(frame)), random_state=13).sort_index()
    # Keep short contiguous runs across the entire development period.
    return frame[(frame.index // 24) % 5 == 0]


def digest(frame):
    return hashlib.sha256(
        pd.util.hash_pandas_object(frame, index=True).values.tobytes()
    ).hexdigest()
