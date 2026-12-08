"""Stateless physical transforms. Window padding repeats the first available observation."""

import numpy as np

from .data import COLS

VIEWS = ("raw", "physical", "polynomial", "nonlinear", "temporal", "sequence")


def physical(task, x):
    t, rh = x[:, 0], x[:, 1 if task == "occupancy" else 3]
    kelvin = t + 273.15
    vapor = rh / 100 * 610.94 * np.exp(17.625 * t / (243.04 + t))  # Pa
    if task == "occupancy":
        w = x[:, 4]
        return np.column_stack(
            (
                vapor,
                1.006 * t + w * (2501 + 1.86 * t),
                x[:, 2] * x[:, 3] / 1000,
                t - (100 - rh) / 5,
            )
        )
    dry = x[:, 2] * 100 - vapor
    w = 0.621945 * vapor / dry
    density = dry / (287.05 * kelvin) + vapor / (461.495 * kelvin)
    return np.column_stack(
        (
            density,
            vapor,
            dry,
            1.006 * t + w * (2501 + 1.86 * t),
            kelvin,
            t * x[:, 1],
            x[:, 2] / kelvin,
        )
    )


def segments(frame):
    seconds = frame.date.to_numpy(dtype="datetime64[s]").astype(np.int64)
    dt = np.diff(seconds, prepend=seconds[0])
    return dt, (dt <= 0) | (dt > 90)


def features(task, frame, view, window, last_only=False):
    if view not in VIEWS:
        raise ValueError(view)
    if last_only and view not in ("temporal", "sequence"):
        frame = frame.iloc[-1:]
    x = frame[COLS[task]].to_numpy(dtype=np.float64)
    if view == "raw":
        return x
    base = np.column_stack((x, physical(task, x)))
    if view == "physical":
        return base
    if view == "nonlinear":
        return np.column_stack((base, np.sign(x) * np.log1p(abs(x))))
    if view == "polynomial":
        i, j = np.triu_indices(x.shape[1])
        return np.column_stack((base, x[:, i] * x[:, j]))
    if task != "occupancy" or window < 2:
        raise ValueError(
            "Temporal views require ordered Occupancy readings and window >= 2"
        )
    dt, reset = segments(frame)
    steps = np.arange(len(x))
    first = np.maximum.accumulate(np.where(reset, steps, 0))
    indices = np.maximum(first[:, None], steps[:, None] - np.arange(window - 1, -1, -1))
    if last_only:
        indices = indices[-1:]
        base, dt = base[-1:] if view != "sequence" else base, dt[-1:]
    if view == "sequence":
        return base[indices]
    history = x[indices]
    if last_only:
        x = x[-1:]
    delta = (x - history[:, -2]) / np.maximum(dt[:, None], 1) * 60
    return np.column_stack(
        (base, delta, history.mean(1), history.std(1), x - history[:, 0])
    )


def physics_target(task, raw):
    # Auxiliary supervised physical quantity, known from sensors at prediction time.
    return physical(task, raw)[:, 1 if task == "occupancy" else 0]
