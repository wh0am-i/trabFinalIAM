"""Local regression, compact sensor rules and mixtures of fitted predictors."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import expit
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.pipeline import make_pipeline

from ..data import TARGET
from ..features import features
from ..models import Model, WeightedCommittee, fit
from .kernels import KernelRidge


class LocalLinear:
    """Distance-weighted local ridge; the prediction is the local intercept."""

    def __init__(self, spec):
        self.spec = spec

    def fit(self, x, y):
        self.x = np.asarray(x, dtype=float)
        self.y = np.asarray(y, dtype=float)
        self.metric = np.asarray(self.spec["metric"])
        self.tree = cKDTree(self.x * self.metric)
        return self

    def predict(self, x):
        return np.concatenate([self.predict_chunk(x[i:i + 256]) for i in range(0, len(x), 256)])

    def predict_chunk(self, x):
        s = self.spec
        d, idx = self.tree.query(x * self.metric, k=min(s["neighbors"], len(self.x)), p=s["order"])
        width = np.maximum(d[:, -1:], 1e-8) * s["bandwidth"]
        w = (1 + (d / width) ** 2) ** (-s["power"])
        w /= w.sum(axis=1, keepdims=True)
        y = self.y[idx]
        mean_y = np.einsum("nk,nk->n", w, y)
        if s["ridge"] is None:
            return mean_y
        dx = (self.x[idx] - x[:, None, :]) * self.metric / width[:, :, None]
        mean_x = np.einsum("nk,nkd->nd", w, dx)
        centered = dx - mean_x[:, None, :]
        weighted = centered * w[:, :, None]
        gram = np.einsum("nki,nkj->nij", weighted, centered)
        rhs = np.einsum("nkd,nk->nd", weighted, y - mean_y[:, None])
        gram += np.eye(dx.shape[-1]) * s["ridge"]
        coef = np.linalg.solve(gram, rhs)
        return mean_y - np.einsum("nd,nd->n", mean_x, coef)


class ExactVacuumLocal:
    """Use a same-vacuum expert when that operating level has nearby support."""

    def __init__(self, spec):
        self.spec = spec

    def fit(self, x, y):
        self.general = LocalLinear(self.spec).fit(x, y)
        self.experts = {}
        # x[:, 1] is the same affine transform for every train and inference reading.
        vacuum = np.round(x[:, 1], 8)
        for level, count in zip(*np.unique(vacuum, return_counts=True), strict=True):
            if count >= 3:
                mask = vacuum == level
                self.experts[level] = LocalLinear(self.spec).fit(x[mask], y[mask])
        return self

    def predict(self, x):
        out = self.general.predict(x)
        if len(x) == 1:
            level = np.round(x[0, 1], 8)
            expert = self.experts.get(level)
            if expert is not None:
                out[:] = self.blend(expert, x, out)
            return out
        vacuum = np.round(x[:, 1], 8)
        for level in np.unique(vacuum):
            expert = self.experts.get(level)
            if expert is not None:
                take = vacuum == level
                out[take] = self.blend(expert, x[take], out[take])
        return out

    def confidence(self, expert, x):
        d, _ = expert.tree.query(x * expert.metric, k=2, p=self.spec["order"])
        return self.spec["exact_strength"] / (1 + (d[:, 1] / self.spec["exact_radius"])**2)

    def blend(self, expert, x, prior):
        return prior + self.confidence(expert, x) * (expert.predict(x) - prior)

    def support(self, x):
        vacuum = np.round(x[:, 1], 8)
        result = np.zeros(len(x))
        for level in np.unique(vacuum):
            expert = self.experts.get(level)
            if expert is not None:
                take = vacuum == level
                result[take] = self.confidence(expert, x[take])
        return result


class ResidualLocal:
    """Remove a smooth global trend before fitting a local correction."""

    def __init__(self, trend, local, residual_weight):
        self.trend = trend
        self.local = local
        self.residual_weight = residual_weight

    def fit(self, x, y):
        self.trend.fit(x, y)
        self.local.fit(x, y - self.trend.predict(x))
        return self

    def predict(self, x):
        return self.trend.predict(x) + self.residual_weight * self.local.predict(x)


class LightRule:
    """Fit a symbolic light/context rule by minimizing weighted training errors."""

    def __init__(self, spec):
        self.spec = spec

    def signal(self, x):
        s = self.spec
        light = x[:, 2]
        if s["view"] == "temporal":
            light = light + s["memory"] * (x[:, 16] - light)
            light = light + s["velocity"] * x[:, 11]
        return light + s["co2"] * (x[:, 3] - 500) + s["temperature"] * (x[:, 0] - 21)

    def fit(self, x, y):
        signal = self.signal(x)
        order = np.argsort(signal, kind="stable")
        values, labels = signal[order], y[order]
        n = len(y)
        changes = np.r_[True, values[1:] != values[:-1], True]
        loss = np.r_[0, np.cumsum(labels * self.spec["class_cost"] - (1 - labels))]
        choices = np.flatnonzero(changes)
        idx = choices[np.argmin(loss[choices])]
        self.cut = values[max(0, idx - 1)] / 2 + values[min(n - 1, idx)] / 2
        if idx == 0:
            self.cut = np.nextafter(values[0], -np.inf)
        elif idx == n:
            self.cut = np.nextafter(values[-1], np.inf)
        return self

    def predict_proba(self, x):
        p = expit((self.signal(x) - self.cut) / self.spec["softness"])
        return np.column_stack((1 - p, p))


class IdentityScaler:
    def transform(self, x):
        return x


@dataclass
class SmoothRegimes:
    """Blend local models continuously according to the measured vacuum."""

    task = "ccpp"
    global_model: object
    experts: list
    centers: np.ndarray
    width: float
    strength: float
    threshold: float = 0.5

    def predict(self, frame, last_only=False):
        vacuum = frame.V.to_numpy()
        if last_only:
            vacuum = vacuum[-1:]
        difference = (vacuum[:, None] - self.centers) / self.width
        logits = -0.5 * difference**2
        gating = np.exp(logits - logits.max(axis=1, keepdims=True))
        gating /= gating.sum(axis=1, keepdims=True)
        local = np.column_stack([m.predict(frame, last_only) for m in self.experts])
        main = self.global_model.predict(frame, last_only)
        return (1 - self.strength) * main + self.strength * (gating * local).sum(axis=1)


@dataclass
class SupportMixture:
    """Increase the contribution of the reference on unsupported vacuum levels."""

    task = "ccpp"
    local: object
    reference: object
    member: dict
    low: float
    high: float
    threshold: float = 0.5

    def predict(self, frame, last_only=False):
        x = features("ccpp", frame, self.member["view"], self.member["window"], last_only)
        x = self.local.scaler.transform(x)
        expert = self.local.model
        if isinstance(expert, ResidualLocal):
            expert = expert.local
        weight = self.low + (self.high - self.low) * expert.support(x)
        return weight * self.local.predict(frame, last_only) + (
            1 - weight) * self.reference.predict(frame, last_only)


def fit_candidate(task, frame, s, cfg, seed, cache):
    name = s["model"]
    if name == "blend":
        members = [fit_candidate(task, frame, spec, cfg, seed, cache) for spec in s["members"]]
        return WeightedCommittee(task, members, weights=np.asarray(s["weights"]))
    if name == "support-mix":
        local = fit_candidate(task, frame, s["member"], cfg, seed, cache)
        reference = fit_candidate(task, frame, s["reference"], cfg, seed, cache)
        return SupportMixture(local, reference, s["member"], s["low"], s["high"])
    if name == "regimes":
        centers = np.quantile(frame.V, [0.15, 0.5, 0.85])
        experts = []
        for center in centers:
            mask = (frame.V - center).abs() <= s["span"]
            experts.append(fit_candidate(task, frame[mask], s["member"], cfg, seed, cache))
        global_model = fit_candidate(task, frame, s["member"], cfg, seed, cache)
        return SmoothRegimes(global_model, experts, centers, s["gate"], s["strength"])
    if name == "boosted":
        return fit_boosted(task, frame, s, cfg, seed)
    if name not in {"local-linear", "light-rule", "kernel-ridge", "exact-vacuum"}:
        return fit(task, frame, s, cfg, seed, cache)
    x = features(task, frame, s["view"], s["window"])
    y = frame[TARGET[task]].to_numpy()
    if name == "light-rule":
        scaler, model = IdentityScaler(), LightRule(s)
    else:
        scaler = StandardScaler().fit(x)
        if name == "kernel-ridge":
            model = KernelRidge(s, cfg["device"])
        else:
            local = ExactVacuumLocal if name == "exact-vacuum" else LocalLinear
            model = local(s)
        if s["trend"] is not None:
            trend = Ridge(alpha=s["trend"])
            if s.get("spline"):
                trend = make_pipeline(SplineTransformer(n_knots=s["spline"], degree=3), trend)
            model = ResidualLocal(trend, model, s["residual_weight"])
    model.fit(scaler.transform(x), y)
    return Model(task, s, scaler, model)


def fit_boosted(task, frame, s, cfg, seed):
    x = features(task, frame, s["view"], s["window"])
    y = frame[TARGET[task]].to_numpy()
    cls = task == "occupancy"
    params = dict(s["params"], random_state=seed)
    if s["backend"] == "xgb":
        from xgboost import XGBClassifier, XGBRegressor

        factory = XGBClassifier if cls else XGBRegressor
        model = factory(n_jobs=cfg["workers"], tree_method="hist", **params)
    elif s["backend"] == "cat":
        from catboost import CatBoostClassifier, CatBoostRegressor

        factory = CatBoostClassifier if cls else CatBoostRegressor
        model = factory(thread_count=cfg["workers"], verbose=False, allow_writing_files=False, **params)
    else:
        from lightgbm import LGBMClassifier, LGBMRegressor

        factory = LGBMClassifier if cls else LGBMRegressor
        model = factory(n_jobs=cfg["workers"], verbosity=-1, **params)
    if s.get("trend") is not None:
        model = ResidualLocal(Ridge(alpha=s["trend"]), model, s.get("residual_weight", 1))
    model.fit(x, y)
    if hasattr(model, "n_jobs"):
        model.n_jobs = 1
    spec = dict(s, model="cat") if s["backend"] == "cat" and s.get("trend") is None else s
    return Model(task, spec, IdentityScaler(), model)
