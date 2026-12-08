"""Evaluate an algebraically equivalent Occupancy deployment of the sealed model."""

from dataclasses import dataclass
import pickle
from copy import deepcopy

import numpy as np
from scipy.interpolate import PPoly
from scipy.special import expit

from ..data import COLS, HOME, partition
from ..experiment import file_hash
from ..io import atomic, save_json
from ..last.inference import SplineTrend
from .release import DECISION, ROOT, measured, p


@dataclass
class AdditiveLogits:
    """Evaluate the fitted quadratic splines directly in the power basis."""

    center: np.ndarray
    scale: np.ndarray
    knots: np.ndarray
    coefficients: np.ndarray
    intercept: float

    @classmethod
    def from_bundle(cls, member):
        trend = SplineTrend.from_pipeline(member.predictor)
        knots, coefficients = [], []
        for curve in trend.splines:
            polynomial = PPoly.from_spline(curve)
            k = curve.k
            start, stop = k, len(curve.t) - k
            knots.append(polynomial.x[start:stop])
            coefficients.append(polynomial.c[:, start:stop - 1].T)
        return cls(member.center, member.scale, np.stack(knots),
                   np.stack(coefficients), trend.intercept)

    def predict(self, sensors):
        z = (sensors - self.center) / self.scale
        z = z.clip(self.knots[:, 0], self.knots[:, -1])
        intervals = (z[:, :, None] >= self.knots[:, 1:-1]).sum(axis=-1)
        features = np.arange(z.shape[1])
        offset = z - self.knots[features, intervals]
        a, b, c = self.coefficients[features, intervals].transpose(2, 0, 1)
        return expit(self.intercept + ((a * offset + b) * offset + c).sum(axis=1))


@dataclass
class OccupancyDeployment:
    instantaneous: AdditiveLogits
    temporal: AdditiveLogits
    weights: np.ndarray
    threshold: float
    window: int
    task: str = "occupancy"

    @classmethod
    def from_frozen(cls, model):
        instant, temporal = model.members
        if (instant.spec["model"] != "additive" or instant.spec["view"] != "raw"
            or instant.spec.get("take") or instant.spec.get("loglight")
            or temporal.spec["model"] != "additive" or temporal.spec["view"] != "temporal"
            or temporal.spec.get("take") != [2, 3, 11, 12, 16, 17, 21, 22, 26, 27]):
            raise ValueError("The fitted feature layout does not match this export")
        return cls(AdditiveLogits.from_bundle(instant), AdditiveLogits.from_bundle(temporal),
                   model.weights, model.threshold, temporal.spec["window"])

    def predict(self, frame, last_only=False):
        if last_only:
            frame = frame.iloc[-self.window:]
        raw = np.column_stack([frame[c].to_numpy(dtype=float, copy=False) for c in COLS[self.task]])
        seconds = frame.date.to_numpy(dtype="datetime64[s]").astype(np.int64)
        dt = np.diff(seconds, prepend=seconds[0])
        steps = np.arange(len(raw))
        start = np.maximum.accumulate(np.where((dt <= 0) | (dt > 90), steps, 0))
        if last_only:
            steps, start, dt = steps[-1:], start[-1:], dt[-1:]
        light_co2 = raw[:, 2:4]
        history = light_co2[np.maximum(start[:, None], steps[:, None] - np.arange(self.window - 1, -1, -1))]
        current = light_co2[steps]
        delta = (current - history[:, -2]) / np.maximum(dt[:, None], 1) * 60
        summary = np.column_stack((current, delta, history.mean(1), history.std(1), current - history[:, 0]))
        return np.column_stack((self.instantaneous.predict(raw[steps]), self.temporal.predict(summary))) @ self.weights

    def decide(self, frame, last_only=False):
        return self.predict(frame, last_only) >= self.threshold


def verify(reference, export, frame, last_only=False):
    a, b = reference.predict(frame, last_only), export.predict(frame, last_only)
    np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(a >= reference.threshold, b >= export.threshold)
    return float(np.max(np.abs(a - b)))


def load_frozen(task):
    frozen = p.read(DECISION)["tasks"][task]["frozen"]
    source = ROOT / task / "models" / (frozen["family"] + ".pkl")
    assert file_hash(source) == frozen["model_sha256"]
    return pickle.loads(source.read_bytes())


def export_and_measure():
    task = "occupancy"
    reference = load_frozen(task)
    export = OccupancyDeployment.from_frozen(reference)
    dev = partition(task)
    checks = {"development": verify(reference, export, dev)}
    positions = np.linspace(0, len(dev) - 1, 512, dtype=int)
    checks["single_reading_development"] = max(
        verify(reference, export, dev.iloc[max(0, i - export.window + 1):i + 1], True)
        for i in positions
    )
    # Official predictions only certify the already decided transformation.
    for name, frame in partition(task, final=True).items():
        checks[name] = verify(reference, export, frame)
    release = HOME / "entrega-etapa5b"
    target = release / "modelos/occupancy-exportacao-equivalente.pkl"
    with atomic(target, "wb") as out:
        pickle.dump(export, out, protocol=5)
    benchmarks = [measured(target, dev, task, export.window, 45) for _ in range(3)]
    info = dict(parent_sha256=p.read(DECISION)["tasks"][task]["frozen"]["model_sha256"],
                export_sha256=file_hash(target), max_error=checks, class_changes=0,
                benchmark_runs=benchmarks)
    save_json(HOME / "validation/etapa5b/exportacao-occupancy.json", info)
    return info


@dataclass
class CubicTrend:
    """A fused sum of fitted cubic splines, evaluated by Horner's method."""

    knots: np.ndarray
    coefficients: np.ndarray
    intercept: float

    @classmethod
    def from_trend(cls, trend):
        knots, coefficients = [], []
        for curve in trend.splines:
            polynomial = PPoly.from_spline(curve)
            k = curve.k
            stop = len(curve.t) - k
            knots.append(polynomial.x[k:stop])
            coefficients.append(polynomial.c[:, k:stop - 1].T)
        return cls(np.stack(knots), np.stack(coefficients), trend.intercept)

    def predict(self, x):
        z = x.clip(self.knots[:, 0], self.knots[:, -1])
        intervals = (z[:, :, None] >= self.knots[:, 1:-1]).sum(axis=-1)
        index = np.arange(z.shape[1])
        offset = z - self.knots[index, intervals]
        a, b, c, d = self.coefficients[index, intervals].transpose(2, 0, 1)
        return self.intercept + (((a * offset + b) * offset + c) * offset + d).sum(axis=1)


def export_ccpp():
    task = "ccpp"
    reference = load_frozen(task)
    export = deepcopy(reference)
    for member in export.members:
        member.predictor.trend = CubicTrend.from_trend(member.predictor.trend)
    dev = partition(task)
    checks = {}
    for name, frame in {"development": dev, **partition(task, final=True)}.items():
        a, b = reference.predict(frame), export.predict(frame)
        np.testing.assert_allclose(a, b, atol=1e-10, rtol=0)
        checks[name] = float(np.max(np.abs(a - b)))
    offsets = np.linspace(0, len(dev) - 1, 512, dtype=int)
    a = reference.predict(dev.iloc[offsets])
    b = np.array([export.predict(dev.iloc[i:i + 1], True)[0] for i in offsets])
    np.testing.assert_allclose(a, b, atol=1e-10, rtol=0)
    checks["single_reading_development"] = float(np.max(np.abs(a - b)))
    target = HOME / "entrega-etapa5b/modelos/ccpp-exportacao-equivalente.pkl"
    with atomic(target, "wb") as out:
        pickle.dump(export, out, protocol=5)
    benchmarks = [measured(target, dev, task, 1, 45) for _ in range(3)]
    info = dict(parent_sha256=p.read(DECISION)["tasks"][task]["frozen"]["model_sha256"],
                export_sha256=file_hash(target), max_error=checks, benchmark_runs=benchmarks)
    save_json(HOME / "validation/etapa5b/exportacao-ccpp.json", info)
    return info
