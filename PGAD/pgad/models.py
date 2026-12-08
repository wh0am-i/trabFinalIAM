from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVC, SVR

from .data import COLS, TARGET
from .features import features, physics_target
from .neural import Neural
from .synthetic import augment

CLASSIC = ["linear", "knn", "rf", "svm", "extra", "cat", "lgbm", "xgb", "skmlp"]
NEURAL = ["mlp", "residual", "tabm", "rbf", "kan", "lnn", "gru", "hybrid", "moe"]
COMPOSITE = ["ensemble", "stack", "pgad"]


def estimator(task, name, s, cfg, seed):
    cls = task == "occupancy"
    jobs = cfg["workers"]
    trees = dict(
        n_estimators=s["trees"],
        max_depth=s["depth"],
        random_state=seed,
        n_jobs=jobs,
        min_samples_leaf=s["leaf"],
    )
    if name == "skmlp":
        from sklearn.compose import TransformedTargetRegressor
        from sklearn.neural_network import MLPClassifier, MLPRegressor

        params = dict(
            hidden_layer_sizes=(s["width"], s["width"]),
            random_state=seed,
            learning_rate_init=s["lr"],
            alpha=s["decay"],
            max_iter=s["epochs"],
            batch_size=min(cfg["batch"], 64),
        )
        return (
            MLPClassifier(**params)
            if cls
            else TransformedTargetRegressor(
                regressor=MLPRegressor(**params), transformer=StandardScaler()
            )
        )
    if name == "linear":
        return (
            LogisticRegression(C=s["C"], max_iter=1000)
            if cls
            else Ridge(alpha=s["alpha"])
        )
    if name == "knn":
        return (KNeighborsClassifier if cls else KNeighborsRegressor)(
            n_neighbors=s["neighbors"], weights="distance"
        )
    if name == "svm":
        return (
            SVC(probability=True, random_state=seed, C=s["C"], gamma=s["gamma"])
            if cls
            else SVR(C=s["C"], gamma=s["gamma"], epsilon=s["epsilon"])
        )
    if name in {"rf", "extra"}:
        family = (
            (RandomForestClassifier, RandomForestRegressor)
            if name == "rf"
            else (ExtraTreesClassifier, ExtraTreesRegressor)
        )
        return family[0 if cls else 1](**trees)
    if name == "cat":
        from catboost import CatBoostClassifier, CatBoostRegressor

        return (CatBoostClassifier if cls else CatBoostRegressor)(
            iterations=s["trees"],
            depth=s["depth"],
            learning_rate=s["boost_lr"],
            random_seed=seed,
            thread_count=jobs,
            verbose=False,
            allow_writing_files=False,
        )
    params = dict(
        n_estimators=s["trees"],
        max_depth=s["depth"],
        learning_rate=s["boost_lr"],
        random_state=seed,
        n_jobs=jobs,
    )
    if name == "lgbm":
        from lightgbm import LGBMClassifier, LGBMRegressor

        if s.get("monotone", False):
            # Raw temperatures only, holding remaining sensors fixed.
            if cls or s["view"] != "raw":
                raise ValueError("Monotone temperature hypothesis requires raw CCPP")
            params["monotone_constraints"] = [-1, 0, 0, 0]
        return (LGBMClassifier if cls else LGBMRegressor)(**params, verbosity=-1)
    if name == "xgb":
        from xgboost import XGBClassifier, XGBRegressor

        return (XGBClassifier if cls else XGBRegressor)(**params, tree_method="hist")
    raise ValueError(name)


@dataclass
class Model:
    task: str
    spec: dict
    scaler: object
    model: object
    threshold: float = 0.5

    def predict(self, frame, last_only=False):
        x = features(
            self.task, frame, self.spec["view"], self.spec["window"], last_only
        )
        x = self.scaler.transform(x.reshape(-1, x.shape[-1])).reshape(x.shape)
        if isinstance(self.model, Neural):
            return self.model.predict(x)
        kwargs = {"thread_count": 1} if self.spec["model"] == "cat" else {}
        if self.task == "occupancy":
            return self.model.predict_proba(x, **kwargs)[:, 1]
        return self.model.predict(x, **kwargs)

    def decide(self, frame, last_only=False):
        return self.predict(frame, last_only).astype(float) >= self.threshold


@dataclass
class Committee:
    task: str
    members: list
    meta: object = None
    threshold: float = 0.5

    def predict(self, frame, last_only=False):
        values = np.column_stack([m.predict(frame, last_only) for m in self.members])
        if self.meta is None:
            return values.mean(1)
        if self.task == "occupancy":
            return self.meta.predict_proba(values)[:, 1]
        return self.meta.predict(values)

    def decide(self, frame, last_only=False):
        return self.predict(frame, last_only).astype(float) >= self.threshold


def single(task, frame, spec, cfg, seed, cache, soft=None):
    name = spec["model"]
    aug = augment(task, frame, spec, cfg, seed, cache)
    x = features(task, aug, spec["view"], spec["window"])
    flat = x.reshape(-1, x.shape[-1])
    scaler = (RobustScaler() if spec["scaler"] == "robust" else StandardScaler()).fit(
        flat
    )
    x = scaler.transform(flat).reshape(x.shape)
    y = aug[TARGET[task]].to_numpy()
    if name in NEURAL:
        aux = physics_target(task, aug[COLS[task]].to_numpy())
        if soft is not None:
            soft = np.pad(soft, (0, len(aug) - len(frame)), constant_values=np.nan)
        model = Neural(task, name, spec).fit(x, y, aux, cfg, seed, soft)
    else:
        model = estimator(task, name, spec, cfg, seed).fit(x, y)
        if hasattr(model, "n_jobs"):
            model.n_jobs = 1
    return Model(task, spec, scaler, model)


def teacher_split(frame, gap):
    """Keep the blend interval in the future and ensure both classes in its past."""
    n = len(frame)
    ids = np.arange(n)
    labels = frame.Occupancy.to_numpy()
    occurrences = [ids[labels == label] for label in (0, 1)]
    nominal = int(0.65 * n)
    for required in (32, 1):
        if min(map(len, occurrences)) < required:
            continue
        first_supported = max(rows[required - 1] for rows in occurrences) + gap + 1
        start = max(nominal, first_supported)
        if start < n:
            return ids[: start - gap], ids[start:]
    raise ValueError("Insufficient chronological history for teacher")


def fit(task, frame, spec, cfg, seed, cache):
    name = spec["model"]
    if name.startswith("legacy-"):
        from .references import fit_reference

        return fit_reference(task, frame, spec, cfg, seed)
    if name not in COMPOSITE:
        return single(task, frame, spec, cfg, seed, cache)
    names = spec["teachers"].split("+")

    def teachers(data):
        members = []
        for i, member in enumerate(names):
            if member not in CLASSIC + ["moe", "residual"]:
                raise ValueError(f"Unsupported teacher {member}")
            settings = dict(spec, model=member, monotone=False, physics_weight=0)
            members.append(single(task, data, settings, cfg, seed + i, cache))
        return Committee(task, members)

    if name == "ensemble":
        return teachers(frame)
    if task == "occupancy":
        train, blend = teacher_split(frame, cfg["gap"])
    else:
        train, blend = train_test_split(np.arange(len(frame)), test_size=0.35, random_state=seed)
    teacher = teachers(frame.iloc[train])
    blend_frame = frame.iloc[blend]
    soft = np.column_stack([m.predict(blend_frame) for m in teacher.members])
    if name == "stack":
        y = blend_frame[TARGET[task]].to_numpy()
        # Constrained least squares supports a blend interval containing one class.
        from scipy.optimize import nnls

        weights = nnls(
            np.vstack([soft, np.ones((1, len(names))) * np.sqrt(len(y))]),
            np.append(y, np.sqrt(len(y))),
        )[0]
        weights = (
            weights / weights.sum()
            if weights.sum()
            else np.full(len(names), 1 / len(names))
        )
        return WeightedCommittee(task, teachers(frame).members, weights=weights)
    targets = np.full(len(frame), np.nan)
    targets[blend] = soft.mean(1)
    student = dict(spec, model=spec["student"])
    return single(task, frame, student, cfg, seed, cache, targets)


@dataclass
class WeightedCommittee(Committee):
    weights: object = None

    def predict(self, frame, last_only=False):
        return (
            np.column_stack([m.predict(frame, last_only) for m in self.members])
            @ self.weights
        )
