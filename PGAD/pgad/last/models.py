"""Fold-local data banks, feature controls and compact inference bundles."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from scipy.special import expit
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, SplineTransformer, StandardScaler

from ..advanced.models import ExactVacuumLocal, LocalLinear, ResidualLocal, fit_candidate
from ..data import COLS, HOME, TARGET
from ..features import features, physical, physics_target
from ..models import NEURAL, WeightedCommittee, estimator, fit, teacher_split
from ..neural import Neural
from ..synthetic import augment

CACHE = HOME / "datasets/etapa4"
GEN_GPU = {"ctgan", "tvae", "diffusion"}


def augment_data(task, frame, s, cfg, seed):
    ratio = s.get("ratio", 0)
    if not ratio:
        return frame
    bank_cfg = dict(cfg, device="cuda" if GEN_GPU.intersection(s["method"].split("+")) else "cpu",
                    workers=1, noise=s.get("noise", 0.07))
    source = frame
    if s["method"] == "light-domain":
        rng = np.random.default_rng(seed)
        amount = round(ratio*len(frame))
        parts = rng.integers(len(frame),size=amount)
        values = frame.iloc[parts].copy()
        values["Light"] = np.maximum(0,values.Light.to_numpy()*rng.uniform(.42,1.55,amount)+rng.normal(0,14,amount))
        values["CO2"] = 410+(values.CO2.to_numpy()-410)*rng.uniform(.72,1.28,amount)
        return pd.concat((frame,values),ignore_index=True)
    if s["method"] == "drift":
        # Repeated contiguous training blocks receive shared sensor offsets.
        rng = np.random.default_rng(seed)
        amount = round(ratio * len(frame))
        block = 30 if task == "occupancy" else 50
        starts = rng.integers(max(1, len(frame) - block + 1), size=(amount + block - 1) // block)
        rows = (starts[:, None] + np.arange(block)).ravel()[:amount].clip(0, len(frame)-1)
        branch = frame.iloc[rows].copy()
        columns = COLS[task]
        perturb = rng.normal(0, s.get("noise", .07), size=(len(starts), len(columns)))
        branch[columns] += np.repeat(perturb, block, axis=0)[:amount] * frame[columns].std().to_numpy()
        return pd.concat([frame, branch], ignore_index=True)
    bank = augment(task, source, dict(method=s["method"], ratio=10, view="raw"),
                   bank_cfg, seed, CACHE)
    real_count = len(source)
    synthetic_count = round(real_count * ratio)
    rng = np.random.default_rng(seed + 908)
    chosen = rng.permutation(len(bank) - real_count)[:synthetic_count] + real_count
    return pd.concat([frame, bank.iloc[chosen]], ignore_index=True)


def matrix(task, frame, s, last_only=False):
    view = s["view"]
    window = s.get("window", 4)
    columns = COLS[task]
    if view in {"temporal", "sequence"}:
        # Only the live causal window is needed for a single prediction.
        if last_only:
            frame = frame.iloc[-window:]
        x = features(task, frame, view, window, last_only)
    else:
        if last_only:
            frame = frame.iloc[-1:]
        known = list(frame.columns)
        if known == columns or known == columns + ["date"]:
            x = frame.to_numpy(dtype=float, copy=False) if known == columns else np.column_stack([frame[c].to_numpy() for c in columns])
        else:
            x = np.column_stack([frame[c].to_numpy(dtype=float, copy=False) for c in columns])
        if s.get("loglight"):
            x = x.copy()
            x[:, 2] = np.log1p(np.maximum(x[:, 2], 0))
        if view != "raw":
            base = physical(task, x)
            if view == "physics-only":
                x = base
            elif view in {"legacy", "poly", "nonlinear"}:
                if view == "legacy":
                    add = (x[:, 2] * x[:, 3] / 1000, x[:, 0] - (100 - x[:, 1]) / 5)
                    x = np.column_stack((x, *add))
                elif view == "poly":
                    i, j = np.triu_indices(x.shape[1])
                    x = np.column_stack((x, base, x[:, i] * x[:, j]))
                else:
                    x = np.column_stack((x, base, np.sign(x) * np.log1p(abs(x))))
            else:
                x = np.column_stack((x, base))
    if s.get("take"):
        x = x[..., s["take"]]
    return x


@dataclass
class Bundle:
    task: str
    spec: dict
    predictor: object
    center: np.ndarray | None = None
    scale: np.ndarray | None = None
    threshold: float = .5

    def predict(self, frame, last_only=False):
        x = matrix(self.task, frame, self.spec, last_only)
        if self.center is not None:
            x = (x - self.center) / self.scale
        if self.task == "occupancy" and hasattr(self.predictor, "predict_proba"):
            kwargs = {"thread_count": 1} if self.spec["model"] == "cat" else {}
            return self.predictor.predict_proba(x, **kwargs)[:, 1]
        kwargs = {"thread_count": 1} if self.spec["model"] == "cat" else {}
        return self.predictor.predict(x, **kwargs)

    def decide(self, frame, last_only=False):
        return self.predict(frame, last_only).astype(float) >= self.threshold


@dataclass
class LinearDecision:
    coef: np.ndarray
    intercept: float

    def predict(self, x):
        return expit(x @ self.coef + self.intercept)


@dataclass
class Calibrated:
    task: str
    model: object
    slope: float
    intercept: float
    threshold: float = .5

    def predict(self, frame, last_only=False):
        p = np.clip(self.model.predict(frame, last_only), 1e-7, 1-1e-7)
        return expit(self.slope * (np.log(p) - np.log1p(-p)) + self.intercept)

    def decide(self, frame, last_only=False):
        return self.predict(frame, last_only) >= self.threshold


class VacuumKernel:
    """Small kernel ridge systems for individual vacuum levels, with global fallback."""

    def __init__(self, spec):
        self.spec = dict({"length":.65,"nugget":.12},**spec)

    def fit(self, x, y):
        self.base = LocalLinear(self.spec).fit(x, y)
        self.experts = {}
        metric = np.asarray(self.spec["metric"])[[0, 2, 3]]
        groups = np.round(x[:, 1], 8)
        for level, count in zip(*np.unique(groups, return_counts=True), strict=True):
            if count < 3:
                continue
            selected = groups == level
            points = x[np.ix_(selected, [0, 2, 3])] * metric
            values = y[selected]
            center = values.mean()
            dist = cdist(points, points, "sqeuclidean")
            k = self.kernel(dist)
            k.flat[::len(k)+1] += self.spec["nugget"]
            coefficients = cho_solve(cho_factor(k, check_finite=False), values - center, check_finite=False)
            self.experts[level] = (points, coefficients, center)
        return self

    def kernel(self, dist):
        length = self.spec["length"]
        radius = np.sqrt(dist) / length
        return (1 + radius) * np.exp(-radius)

    def predict(self, x):
        out = self.base.predict(x)
        groups = np.round(x[:, 1], 8)
        metric = np.asarray(self.spec["metric"])[[0, 2, 3]]
        coords = x[:, [0, 2, 3]] * metric
        for level in np.unique(groups):
            entry = self.experts.get(level)
            if entry is None:
                continue
            select = groups == level
            points, coef, center = entry
            dist = cdist(coords[select], points, "sqeuclidean")
            quality = np.partition(dist, kth=1, axis=1)[:, 1]
            weight = self.spec["exact_strength"] / (1 + quality / self.spec["exact_radius"]**2)
            prediction = center + self.kernel(dist) @ coef
            out[select] += weight * (prediction - out[select])
        return out


def device_for(s):
    if any(device_for(m) == "cuda" for m in s.get("members", ())):
        return "cuda"
    if s.get("base") and device_for(s["base"]) == "cuda":
        return "cuda"
    name = s["model"]
    if name == "archive":
        return "cpu"
    if name in {*NEURAL, "pgad", "embed", "tcn", "nca", "kernel-ridge"}:
        return "cuda"
    if s.get("ratio") and GEN_GPU.intersection(s["method"].split("+")):
        return "cuda"
    return "cpu"


def fit_model(task, frame, s, cfg, seed):
    name = s["model"]
    if name == "archive":
        return fit_candidate(task, frame, s["spec"], dict(cfg, device="cpu"), seed, HOME / "datasets")
    if name == "mix":
        members = [fit_model(task, frame, spec, cfg, seed) for spec in s["members"]]
        return WeightedCommittee(task, members, weights=np.asarray(s["weights"]))
    if name == "calibrated":
        train, hold = teacher_split(frame, cfg["gap"])
        reference = fit_model(task, frame.iloc[train], s["base"], cfg, seed)
        p = np.clip(reference.predict(frame.iloc[hold]), 1e-7, 1-1e-7)
        y = frame.iloc[hold][TARGET[task]].to_numpy()
        slope, offset = 1., 0.
        if len(np.unique(y)) == 2:
            calibrator = LogisticRegression(C=s.get("calibration_C",1.0)).fit(
                (np.log(p)-np.log1p(-p))[:,None],y)
            if calibrator.coef_[0,0] > 0:
                slope, offset = float(calibrator.coef_[0,0]), float(calibrator.intercept_[0])
        model = fit_model(task, frame, s["base"], cfg, seed)
        return Calibrated(task, model, slope, offset)
    if name == "legacy-LogisticRegression":
        from ..references import fit_reference
        return fit_reference(task, frame, s, dict(cfg, device="cpu"), seed)
    if name == "light-rule":
        return fit_candidate(task, frame, s, cfg, seed, CACHE)

    # Composite fitting performs its own synthesis inside the teacher/student protocol.
    if name in {"pgad", "stack", "ensemble"}:
        return fit(task, frame, s, cfg, seed, CACHE)
    augmented = augment_data(task, frame, s, cfg, seed)
    x = matrix(task, augmented, s)
    y = augmented[TARGET[task]].to_numpy()
    kind = s.get("scale", "standard")
    cls = task == "occupancy"
    scaler = {"standard": StandardScaler, "robust": RobustScaler}.get(kind)
    center = scale = None
    if scaler:
        transform = scaler().fit(x.reshape(-1, x.shape[-1]))
        center, scale = (transform.mean_ if kind == "standard" else transform.center_), transform.scale_
        x = (x - center) / scale
    weights = None
    if s.get("ratio") and s.get("synthetic_weight", 1) != 1:
        weights = np.ones(len(y))
        weights[len(frame):] = s["synthetic_weight"]
    if name == "logit":
        clf = LogisticRegression(C=s["C"], max_iter=600, class_weight={0: 1, 1: s["positive"]})
        clf.fit(x, y, sample_weight=weights)
        model = LinearDecision(clf.coef_[0], float(clf.intercept_[0]))
        if s.get("fuse"):
            if center is not None:
                model.coef = model.coef / scale
                model.intercept -= float(center @ model.coef)
                center = scale = None
            if s["fuse"] == "f32":
                model.coef = model.coef.astype(np.float32)
            elif s["fuse"] == "onnx":
                from .inference import OnnxDecision
                model = OnnxDecision.from_coefficients(model.coef,model.intercept)
    elif name in {"local-linear", "exact-vacuum", "vacuum-kernel"}:
        local = {"local-linear": LocalLinear, "exact-vacuum": ExactVacuumLocal,
                 "vacuum-kernel": VacuumKernel}[name](s)
        if s.get("trend"):
            trend = Ridge(alpha=s["trend"])
            if s.get("spline"):
                trend = make_pipeline(SplineTransformer(n_knots=s["spline"], degree=3), trend)
            local = ResidualLocal(trend, local, s.get("residual_weight", 1))
        model = local.fit(x, y)
        if s.get("fuse") == "spline" and s.get("spline") and isinstance(model,ResidualLocal):
            from .inference import SplineTrend
            model.trend = SplineTrend.from_pipeline(model.trend)
    elif name == "additive":
        model = additive(cls, s, x, y, weights)
    elif name in {"embed", "tcn", "nca"}:
        from .neural_extra import fit_special
        model = fit_special(task, x, y, s, cfg, seed)
    elif name in NEURAL:
        aux = physics_target(task, augmented[COLS[task]].to_numpy())
        model = Neural(task, name, s).fit(x, y, aux, cfg, seed)
    elif name == "kernel-ridge":
        from ..advanced.kernels import KernelRidge
        model = ResidualLocal(Ridge(s["trend"]), KernelRidge(s, cfg["device"]), 1).fit(x, y)
    else:
        model = estimator(task, name, s, cfg, seed)
        model.fit(x, y, **({"sample_weight": weights} if weights is not None else {}))
        if hasattr(model, "n_jobs"):
            model.n_jobs = 1
    return Bundle(task, s, model, center, scale)


def additive(cls, s, x, y, weights):
    transform = SplineTransformer(n_knots=s.get("spline", 5), degree=2)
    model = LogisticRegression(C=s["C"], max_iter=500, class_weight={0:1, 1:s["positive"]}) if cls else Ridge(s["alpha"])
    return make_pipeline(transform, model).fit(x, y, **{f"{model.__class__.__name__.lower()}__sample_weight": weights})
