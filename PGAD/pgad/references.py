"""Re-fit the six published configurations, isolating them from PGAD selection."""

import json
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVC, SVR

from .data import COLS, HOME, TARGET
from .io import save_json
from .models import Model

# Read the original neural implementation without generating bytecode in src/.
original = HOME.parent / "src"
previous = sys.dont_write_bytecode
sys.path.insert(0, str(original))
try:
    sys.dont_write_bytecode = True
    from desafio_final_iam import lnn_models as legacy
finally:
    sys.dont_write_bytecode = previous
    sys.path.remove(str(original))


class ReferenceModel(Model):
    def predict(self, frame, last_only=False):
        if last_only:
            frame = frame.iloc[-1:]
        x = self.scaler.transform(inputs(self.task, frame))
        if self.task == "occupancy":
            return self.model.predict_proba(x)[:, 1]
        return self.model.predict(x)


def inputs(task, frame):
    x = frame[COLS[task]].to_numpy()
    if task == "occupancy":
        return np.column_stack(
            (x, x[:, 2] * x[:, 3] / 1000, x[:, 0] - (100 - x[:, 1]) / 5)
        )
    return np.column_stack((x, x[:, 2] / (x[:, 0] + 273.15), x[:, 0] * x[:, 1]))


def fit_reference(task, frame, s, cfg, seed):
    name = s["model"].removeprefix("legacy-")
    pars = s["params"].copy()
    scaler = RobustScaler() if pars.pop("scaler") == "robust" else StandardScaler()
    x = scaler.fit_transform(inputs(task, frame))
    y = frame[TARGET[task]].to_numpy()
    cls = task == "occupancy"
    if name == "MLP" or name == "LNN":
        if name == "MLP":
            pars["hidden_dims"] = tuple(
                pars.pop(f"hidden_{i + 1}") for i in range(pars.pop("n_layers"))
            )
            family = legacy.TorchMLPClassifier if cls else legacy.TorchMLPRegressor
        else:
            family = legacy.LNNClassifier if cls else legacy.LNNRegressor
        model = family(**pars, epochs=1 if cfg["smoke"] else 80, random_state=seed)
        with patch.object(
            legacy, "_get_device", return_value=torch.device(cfg["device"])
        ):
            model.fit(x, y)
        model.model_.cpu().eval()
        model.device_ = torch.device("cpu")
    else:
        if name == "RandomForest":
            ctor = RandomForestClassifier if cls else RandomForestRegressor
            model = ctor(**pars, n_jobs=cfg["workers"], random_state=seed)
        elif name == "KNN":
            ctor = KNeighborsClassifier if cls else KNeighborsRegressor
            model = ctor(**pars, n_jobs=cfg["workers"])
        elif name == "LogisticRegression":
            model = LogisticRegression(**pars, max_iter=1000, random_state=seed)
        elif name == "RidgeLinear":
            model = Ridge(**pars)
        elif name == "SVM_RBF":
            model = SVC(**pars, probability=True, random_state=seed)
        elif name == "SVR_RBF":
            model = SVR(**pars)
        else:
            raise ValueError(name)
        model.fit(x, y)
        if hasattr(model, "n_jobs"):
            model.n_jobs = 1
    return ReferenceModel(task, s, scaler, model)


def references(run, task, frame, cfg):
    from .experiment import summarize

    prefix = "eixo_a" if task == "occupancy" else "eixo_b"
    data = HOME.parent / "data"
    archive = json.loads(
        (data / "05_model_input" / (prefix + "_best_params.json")).read_text()
    )
    published = pd.read_csv(
        data / "08_reporting" / (prefix + "_metrics.csv")
    ).set_index("model")
    rows = []
    for name, entry in archive.items():
        s = dict(
            model="legacy-" + name, view="legacy", window=1, params=entry["params"]
        )
        result = summarize(run, task, frame, s, cfg)
        row = published.loc[name]
        metric = "test_f1" if task == "occupancy" else "test_rmse_mw"
        rows.append(
            dict(
                model=name,
                metric=metric,
                published_test=float(row[metric]),
                pgad_validation=result["score_mean"]
                * (1 if task == "occupancy" else -1),
                seed_sd=result["score_std"],
            )
        )
        save_json(run / "references" / (name + ".json"), result)
    pd.DataFrame(rows).to_csv(run / "references" / "comparison.csv", index=False)
