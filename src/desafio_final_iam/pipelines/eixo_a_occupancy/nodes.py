"""Nós do pipeline Eixo A — Classificação (Occupancy Detection) com Optuna Avançado, MLflow, MLP (CUDA) e LNN (CUDA)."""

from __future__ import annotations

import logging
import pickle
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import optuna
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVC

from desafio_final_iam.lnn_models import LNNClassifier, TorchMLPClassifier
from desafio_final_iam.mlflow_utils import flatten_params, setup_mlflow

optuna.logging.set_verbosity(optuna.logging.WARNING)
logger = logging.getLogger(__name__)

BASE_FEATURES = ["Temperature", "Humidity", "Light", "CO2", "HumidityRatio"]
TARGET_COL = "Occupancy"


def add_physical_features_a(df: pd.DataFrame) -> pd.DataFrame:
    """Adiciona features físicas derivadas para automação predial."""
    out = df[BASE_FEATURES].copy()
    out["Light_x_CO2"] = (out["Light"] * out["CO2"]) / 1000.0
    out["DewPoint_Approx"] = out["Temperature"] - (100.0 - out["Humidity"]) / 5.0
    return out


def _make_scaler(name: str):
    return RobustScaler() if name == "robust" else StandardScaler()


def _build_eixo_a_pipeline(
    model_name: str,
    params: dict[str, Any],
    random_state: int,
    epochs_override: int | None = None,
) -> Pipeline:
    scaler = _make_scaler(params.get("scaler", "standard"))
    if model_name == "LogisticRegression":
        clf = LogisticRegression(
            C=float(params["C"]),
            class_weight=params["class_weight"],
            max_iter=1000,
            random_state=random_state,
        )
    elif model_name == "KNN":
        clf = KNeighborsClassifier(
            n_neighbors=int(params["n_neighbors"]),
            weights=params["weights"],
            metric=params["metric"],
            p=int(params.get("p", 2)),
            n_jobs=-1,
        )
    elif model_name == "RandomForest":
        clf = RandomForestClassifier(
            n_estimators=int(params["n_estimators"]),
            max_depth=int(params["max_depth"]),
            min_samples_split=int(params["min_samples_split"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
            max_features=params["max_features"],
            class_weight=params["class_weight"],
            random_state=random_state,
            n_jobs=-1,
        )
    elif model_name == "SVM_RBF":
        clf = SVC(
            C=float(params["C"]),
            gamma=params["gamma"] if params["gamma"] in ("scale", "auto") else float(params["gamma"]),
            class_weight=params["class_weight"],
            kernel="rbf",
            probability=True,
            random_state=random_state,
        )
    elif model_name == "MLP":
        n_layers = int(params["n_layers"])
        hidden_dims = tuple(int(params[f"hidden_{i}"]) for i in range(1, n_layers + 1))
        clf = TorchMLPClassifier(
            hidden_dims=hidden_dims,
            activation=params["activation"],
            dropout=float(params["dropout"]),
            use_batchnorm=bool(params["use_batchnorm"]),
            lr=float(params["lr"]),
            weight_decay=float(params["weight_decay"]),
            batch_size=int(params["batch_size"]),
            use_pos_weight=bool(params["use_pos_weight"]),
            epochs=int(epochs_override or params.get("epochs", 40)),
            random_state=random_state,
        )
    elif model_name == "LNN":
        clf = LNNClassifier(
            units=int(params["units"]),
            wiring_type=params["wiring_type"],
            backbone_layers=int(params.get("backbone_layers", 1)),
            backbone_dropout=float(params.get("backbone_dropout", 0.0)),
            lr=float(params["lr"]),
            weight_decay=float(params["weight_decay"]),
            batch_size=int(params["batch_size"]),
            use_pos_weight=bool(params["use_pos_weight"]),
            epochs=int(epochs_override or params.get("epochs", 40)),
            random_state=random_state,
        )
    else:
        raise ValueError(f"Modelo desconhecido: {model_name}")
    return Pipeline([("scaler", scaler), ("clf", clf)])


def _suggest_eixo_a_params(model_name: str, trial: optuna.Trial) -> dict[str, Any]:
    scaler = trial.suggest_categorical("scaler", ["standard", "robust"])
    if model_name == "LogisticRegression":
        return {
            "scaler": scaler,
            "C": trial.suggest_float("C", 1e-3, 100.0, log=True),
            "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        }
    if model_name == "KNN":
        metric = trial.suggest_categorical("metric", ["euclidean", "manhattan", "minkowski"])
        p = trial.suggest_int("p", 1, 3) if metric == "minkowski" else 2
        return {
            "scaler": scaler,
            "n_neighbors": trial.suggest_int("n_neighbors", 1, 45, step=2),
            "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
            "metric": metric,
            "p": p,
        }
    if model_name == "RandomForest":
        return {
            "scaler": "standard",
            "n_estimators": trial.suggest_int("n_estimators", 100, 450, step=50),
            "max_depth": trial.suggest_int("max_depth", 4, 32),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 12),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 6),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.6, 0.8, None]),
            "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        }
    if model_name == "SVM_RBF":
        gamma_mode = trial.suggest_categorical("gamma_mode", ["scale", "float"])
        gamma = "scale" if gamma_mode == "scale" else trial.suggest_float("gamma_val", 1e-4, 2.0, log=True)
        return {
            "scaler": scaler,
            "C": trial.suggest_float("C", 0.05, 200.0, log=True),
            "gamma": gamma,
            "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        }
    if model_name == "MLP":
        n_layers = trial.suggest_int("n_layers", 2, 3)
        p = {
            "scaler": scaler,
            "n_layers": n_layers,
            "activation": trial.suggest_categorical("activation", ["relu", "silu", "gelu"]),
            "dropout": trial.suggest_float("dropout", 0.0, 0.35),
            "use_batchnorm": trial.suggest_categorical("use_batchnorm", [True, False]),
            "lr": trial.suggest_float("lr", 5e-4, 1.5e-2, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [128, 256, 512]),
            "use_pos_weight": trial.suggest_categorical("use_pos_weight", [False, True]),
        }
        for i in range(1, n_layers + 1):
            p[f"hidden_{i}"] = trial.suggest_categorical(f"hidden_{i}", [32, 64, 128, 256])
        return p
    if model_name == "LNN":
        wiring = trial.suggest_categorical("wiring_type", ["autoncp", "fully_connected"])
        return {
            "scaler": scaler,
            "wiring_type": wiring,
            "units": trial.suggest_categorical("units", [16, 24, 32, 48, 64]),
            "backbone_layers": trial.suggest_int("backbone_layers", 1, 2) if wiring == "fully_connected" else 1,
            "backbone_dropout": trial.suggest_float("backbone_dropout", 0.0, 0.25) if wiring == "fully_connected" else 0.0,
            "lr": trial.suggest_float("lr", 1e-3, 1.5e-2, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [128, 256, 512]),
            "use_pos_weight": trial.suggest_categorical("use_pos_weight", [False, True]),
        }
    raise ValueError(model_name)


def prepare_eixo_a_data(
    train_raw: pd.DataFrame,
    test1_raw: pd.DataFrame,
    test2_raw: pd.DataFrame,
    test_size: float,
    random_state: int,
    reporting_dir: str,
) -> dict[str, Any]:
    """Gera EDA física e faz split estratificado sem data leakage."""
    rep_dir = Path(reporting_dir)
    rep_dir.mkdir(parents=True, exist_ok=True)

    corr = train_raw[BASE_FEATURES + [TARGET_COL]].corr()
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Eixo A (Occupancy) — Correlação de Pearson")
    fig.tight_layout()
    fig.savefig(rep_dir / "eixo_a_eda_corr.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    for cls, label, color in [(0, "Vazia (0)", "#3b82f6"), (1, "Ocupada (1)", "#ef4444")]:
        sub = train_raw[train_raw[TARGET_COL] == cls]
        ax.scatter(sub["CO2"], sub["Light"], s=10, alpha=0.45, label=label, c=color)
    ax.set_xlabel("CO2 (ppm)")
    ax.set_ylabel("Light (Lux)")
    ax.set_title("Eixo A — Dispersão Física: Light vs CO2")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(rep_dir / "eixo_a_eda_scatter.png", dpi=140)
    plt.close(fig)

    X_base = train_raw[BASE_FEATURES].copy()
    X_fe = add_physical_features_a(train_raw)
    y = train_raw[TARGET_COL].astype(int).to_numpy()

    idx = np.arange(len(train_raw))
    idx_train, idx_test = train_test_split(
        idx, test_size=test_size, random_state=random_state, stratify=y
    )

    return {
        "X_train_base": X_base.iloc[idx_train].reset_index(drop=True),
        "X_test_base": X_base.iloc[idx_test].reset_index(drop=True),
        "X_train_fe": X_fe.iloc[idx_train].reset_index(drop=True),
        "X_test_fe": X_fe.iloc[idx_test].reset_index(drop=True),
        "y_train": y[idx_train],
        "y_test": y[idx_test],
        "X_oot1_fe": add_physical_features_a(test1_raw),
        "y_oot1": test1_raw[TARGET_COL].astype(int).to_numpy(),
        "X_oot2_fe": add_physical_features_a(test2_raw),
        "y_oot2": test2_raw[TARGET_COL].astype(int).to_numpy(),
    }


def tune_eixo_a_optuna(
    data_bundle: dict[str, Any],
    cv_folds: int,
    random_state: int,
    optuna_params: dict[str, Any],
    neural_params: dict[str, Any],
    mlflow_params: dict[str, Any],
    reporting_dir: str,
) -> dict[str, Any]:
    """Fase 1: Busca avançada de hiperparâmetros com Optuna (TPE multivariado + MedianPruner)."""
    rep_dir = Path(reporting_dir)
    rep_dir.mkdir(parents=True, exist_ok=True)

    setup_mlflow(
        experiment_name=mlflow_params["experiment_eixo_a"],
        tracking_uri=mlflow_params["tracking_uri"],
        artifact_location=mlflow_params.get("artifact_location"),
    )

    X_train_fe = data_bundle["X_train_fe"]
    y_train = data_bundle["y_train"]
    storage = optuna_params.get("storage")

    model_specs = [
        ("LogisticRegression", int(optuna_params["n_trials_fast"])),
        ("KNN", int(optuna_params["n_trials_fast"])),
        ("RandomForest", int(optuna_params["n_trials_medium"])),
        ("SVM_RBF", int(optuna_params["n_trials_medium"])),
        ("MLP", int(optuna_params["n_trials_neural"])),
        ("LNN", int(optuna_params["n_trials_neural"])),
    ]

    best_params_out: dict[str, Any] = {}
    histories: dict[str, list[float]] = {}

    for model_name, n_trials in model_specs:
        logger.info("[Eixo A | Optuna] Buscando hiperparâmetros para %s (%d trials)...", model_name, n_trials)
        is_neural = model_name in ("MLP", "LNN")
        n_splits = 3 if is_neural else cv_folds
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        epochs_tune = (
            int(neural_params["mlp_epochs_tune"]) if model_name == "MLP" else int(neural_params["lnn_epochs_tune"])
        )

        def objective(trial: optuna.Trial) -> float:
            params = _suggest_eixo_a_params(model_name, trial)
            fold_scores: list[float] = []
            for step, (tr_idx, va_idx) in enumerate(cv.split(X_train_fe, y_train)):
                pipe = _build_eixo_a_pipeline(
                    model_name,
                    params,
                    random_state=random_state,
                    epochs_override=epochs_tune if is_neural else None,
                )
                pipe.fit(X_train_fe.iloc[tr_idx], y_train[tr_idx])
                preds = pipe.predict(X_train_fe.iloc[va_idx])
                score = float(f1_score(y_train[va_idx], preds))
                fold_scores.append(score)
                trial.report(float(np.mean(fold_scores)), step=step)
                if trial.should_prune():
                    raise optuna.TrialPruned()
            return float(np.mean(fold_scores))

        study_name = f"eixo_a_{model_name.lower()}_v2"
        study = optuna.create_study(
            study_name=study_name,
            storage=storage,
            load_if_exists=True,
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=random_state, multivariate=True),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
        )
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

        # Reconstroi dicionário limpo dos melhores parâmetros
        bp = dict(study.best_params)
        if model_name == "SVM_RBF":
            bp["gamma"] = "scale" if bp.pop("gamma_mode", "scale") == "scale" else bp.pop("gamma_val")

        best_params_out[model_name] = {
            "best_cv_f1": round(float(study.best_value), 5),
            "n_trials": n_trials,
            "n_pruned": sum(1 for t in study.trials if t.state == optuna.trial.TrialState.PRUNED),
            "params": bp,
        }
        histories[model_name] = [
            float(t.value) for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None
        ]
        logger.info("[Eixo A | Optuna] %s -> Melhor CV F1 = %.5f", model_name, study.best_value)

    # Gráfico de calibração / histórico do Optuna (2x3)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2))
    for ax, (mname, vals) in zip(axes.flat, histories.items()):
        xs = np.arange(1, len(vals) + 1)
        best_so_far = np.maximum.accumulate(vals) if vals else []
        ax.scatter(xs, vals, s=18, alpha=0.55, label="Trial CV F1", color="#3b82f6")
        ax.plot(xs, best_so_far, color="#ef4444", lw=2, label=f"Melhor ({max(vals):.4f})")
        ax.set_title(f"{mname} ({len(vals)} completos)")
        ax.set_xlabel("Trial")
        ax.set_ylabel("CV F1")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    fig.suptitle("Eixo A — Calibração de Hiperparâmetros com Optuna (TPE Multivariado)", fontsize=13)
    fig.tight_layout()
    fig.savefig(rep_dir / "eixo_a_optuna_history.png", dpi=140)
    plt.close(fig)

    with mlflow.start_run(run_name="EixoA_Optuna_Search_Summary"):
        for mname, info in best_params_out.items():
            mlflow.log_metric(f"optuna_best_cv_f1_{mname}", info["best_cv_f1"])
        mlflow.log_artifact(str(rep_dir / "eixo_a_optuna_history.png"), artifact_path="optuna")

    return best_params_out


def _benchmark_inference_ms(model: Pipeline, X_sample: pd.DataFrame) -> float:
    t0 = time.perf_counter()
    _ = model.predict_proba(X_sample)
    return ((time.perf_counter() - t0) * 1000.0) / max(len(X_sample), 1)


def _model_size_kb(model: Any) -> float:
    return len(pickle.dumps(model)) / 1024.0


def train_eval_eixo_a(
    data_bundle: dict[str, Any],
    best_params_bundle: dict[str, Any],
    cv_folds: int,
    random_state: int,
    neural_params: dict[str, Any],
    mlflow_params: dict[str, Any],
    reporting_dir: str,
    models_dir: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fase 2: Treina os modelos finais com os melhores hiperparâmetros do Optuna e registra no MLflow."""
    rep_dir = Path(reporting_dir)
    mod_dir = Path(models_dir)
    rep_dir.mkdir(parents=True, exist_ok=True)
    mod_dir.mkdir(parents=True, exist_ok=True)

    setup_mlflow(
        experiment_name=mlflow_params["experiment_eixo_a"],
        tracking_uri=mlflow_params["tracking_uri"],
        artifact_location=mlflow_params.get("artifact_location"),
    )

    X_train_base = data_bundle["X_train_base"]
    X_train_fe = data_bundle["X_train_fe"]
    X_test_fe = data_bundle["X_test_fe"]
    y_train = data_bundle["y_train"]
    y_test = data_bundle["y_test"]
    X_oot1_fe, y_oot1 = data_bundle["X_oot1_fe"], data_bundle["y_oot1"]
    X_oot2_fe, y_oot2 = data_bundle["X_oot2_fe"], data_bundle["y_oot2"]

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    fe_pipe_base = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=500))])
    fe_pipe_new = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=500))])
    f1_base = float(cross_val_score(fe_pipe_base, X_train_base, y_train, cv=cv, scoring="f1").mean())
    f1_fe = float(cross_val_score(fe_pipe_new, X_train_fe, y_train, cv=cv, scoring="f1").mean())

    with mlflow.start_run(run_name="EixoA_FeatureEngineering_Ablation"):
        mlflow.log_metrics({"cv_f1_base_5_sensors": f1_base, "cv_f1_with_physical_fe": f1_fe, "delta_f1": f1_fe - f1_base})
        mlflow.log_artifact(str(rep_dir / "eixo_a_eda_corr.png"), artifact_path="eda")
        mlflow.log_artifact(str(rep_dir / "eixo_a_eda_scatter.png"), artifact_path="eda")

    results: list[dict[str, Any]] = []
    fitted_models: dict[str, Pipeline] = {}
    roc_data: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}

    for model_name, info in best_params_bundle.items():
        params = info["params"]
        epochs_final = None
        if model_name == "MLP":
            epochs_final = int(neural_params["mlp_epochs_final"])
        elif model_name == "LNN":
            epochs_final = int(neural_params["lnn_epochs_final"])

        best_pipe = _build_eixo_a_pipeline(
            model_name, params, random_state=random_state, epochs_override=epochs_final
        )
        t_fit0 = time.perf_counter()
        best_pipe.fit(X_train_fe, y_train)
        fit_time_s = time.perf_counter() - t_fit0

        y_proba = best_pipe.predict_proba(X_test_fe)[:, 1]
        y_pred = (y_proba >= 0.5).astype(int)

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred))
        rec = float(recall_score(y_test, y_pred))
        f1 = float(f1_score(y_test, y_pred))
        auc = float(roc_auc_score(y_test, y_proba))
        oot1_f1 = float(f1_score(y_oot1, best_pipe.predict(X_oot1_fe)))
        oot2_f1 = float(f1_score(y_oot2, best_pipe.predict(X_oot2_fe)))
        inf_ms = _benchmark_inference_ms(best_pipe, X_test_fe)
        size_kb = _model_size_kb(best_pipe)

        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_data[model_name] = (fpr, tpr, auc)
        fitted_models[model_name] = best_pipe

        with mlflow.start_run(run_name=f"EixoA_Final_{model_name}"):
            mlflow.log_params(flatten_params(params))
            mlflow.log_param("model_family", model_name)
            mlflow.log_param("optuna_trials", info["n_trials"])
            mlflow.log_metrics(
                {
                    "cv_f1_best": float(info["best_cv_f1"]),
                    "test_accuracy": acc,
                    "test_precision": prec,
                    "test_recall": rec,
                    "test_f1": f1,
                    "test_roc_auc": auc,
                    "oot1_f1": oot1_f1,
                    "oot2_f1": oot2_f1,
                    "fit_time_s": fit_time_s,
                    "inference_ms_per_sample": inf_ms,
                    "model_size_kb": size_kb,
                }
            )

        results.append(
            {
                "model": model_name,
                "cv_f1": float(info["best_cv_f1"]),
                "test_accuracy": round(acc, 5),
                "test_precision": round(prec, 5),
                "test_recall": round(rec, 5),
                "test_f1": round(f1, 5),
                "test_roc_auc": round(auc, 5),
                "oot1_f1": round(oot1_f1, 5),
                "oot2_f1": round(oot2_f1, 5),
                "fit_time_s": round(fit_time_s, 3),
                "inference_ms_per_sample": round(inf_ms, 5),
                "model_size_kb": round(size_kb, 2),
                "best_params": str(params),
            }
        )

    metrics_df = pd.DataFrame(results).sort_values("test_f1", ascending=False).reset_index(drop=True)
    best_model_name = str(metrics_df.iloc[0]["model"])
    best_model = fitted_models[best_model_name]
    with open(mod_dir / "eixo_a_best_model.pkl", "wb") as f:
        pickle.dump(best_model, f)

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for name, (fpr, tpr, auc) in roc_data.items():
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC={auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Eixo A — Curvas ROC Comparativas (Optuna Avançado + MLP + LNN)")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(rep_dir / "eixo_a_roc_curves.png", dpi=140)
    plt.close(fig)

    cm_models = list(dict.fromkeys([best_model_name, "MLP", "LNN"]))
    fig, axes = plt.subplots(1, len(cm_models), figsize=(5 * len(cm_models), 4.2))
    if len(cm_models) == 1:
        axes = [axes]
    for ax, mname in zip(axes, cm_models):
        cm = confusion_matrix(y_test, fitted_models[mname].predict(X_test_fe), normalize="true")
        sns.heatmap(cm, annot=True, fmt=".3f", cmap="Blues", ax=ax, vmin=0, vmax=1)
        ax.set_title(f"{mname} (Normalizada)")
        ax.set_xlabel("Predito")
        ax.set_ylabel("Real")
    fig.tight_layout()
    fig.savefig(rep_dir / "eixo_a_confusion_matrices.png", dpi=140)
    plt.close(fig)

    best_proba = best_model.predict_proba(X_test_fe)[:, 1]
    thresholds = np.linspace(0.05, 0.95, 91)
    costs, f1s, precs, recs = [], [], [], []
    for th in thresholds:
        pred_th = (best_proba >= th).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred_th).ravel()
        costs.append(1.0 * fp + 3.0 * fn)
        f1s.append(f1_score(y_test, pred_th))
        precs.append(precision_score(y_test, pred_th, zero_division=0))
        recs.append(recall_score(y_test, pred_th, zero_division=0))
    opt_threshold = float(thresholds[int(np.argmin(costs))])

    fig, ax1 = plt.subplots(figsize=(8, 4.8))
    ax1.plot(thresholds, f1s, label="F1-Score", lw=2)
    ax1.plot(thresholds, precs, label="Precision", ls="--")
    ax1.plot(thresholds, recs, label="Recall", ls="--")
    ax1.axvline(opt_threshold, color="red", ls=":", lw=2, label=f"Limiar ótimo={opt_threshold:.2f}")
    ax1.set_xlabel("Threshold")
    ax1.set_ylabel("Métrica")
    ax1.legend(loc="lower left")
    ax1.grid(True, alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(thresholds, costs, color="black", alpha=0.65, lw=1.8)
    ax2.set_ylabel("Custo Operacional (1*FP + 3*FN)")
    ax1.set_title(f"Eixo A — Threshold Tuning ({best_model_name})")
    fig.tight_layout()
    fig.savefig(rep_dir / "eixo_a_threshold_tuning.png", dpi=140)
    plt.close(fig)

    with mlflow.start_run(run_name="EixoA_Final_Summary_Artifacts"):
        mlflow.log_param("best_model", best_model_name)
        mlflow.log_metric("optimal_threshold_cost_3fn_1fp", opt_threshold)
        mlflow.log_artifact(str(rep_dir / "eixo_a_roc_curves.png"), artifact_path="evaluation")
        mlflow.log_artifact(str(rep_dir / "eixo_a_confusion_matrices.png"), artifact_path="evaluation")
        mlflow.log_artifact(str(rep_dir / "eixo_a_threshold_tuning.png"), artifact_path="evaluation")
        mlflow.log_artifact(str(mod_dir / "eixo_a_best_model.pkl"), artifact_path="models")

    summary = {
        "best_model": best_model_name,
        "fe_ablation_cv_f1_base": round(f1_base, 5),
        "fe_ablation_cv_f1_physical": round(f1_fe, 5),
        "optimal_threshold": round(opt_threshold, 3),
        "best_test_f1": float(metrics_df.iloc[0]["test_f1"]),
        "best_test_roc_auc": float(metrics_df.iloc[0]["test_roc_auc"]),
    }
    return metrics_df, summary
