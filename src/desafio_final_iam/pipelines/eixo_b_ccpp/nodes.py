"""Nós do pipeline Eixo B — Regressão (CCPP) com Optuna Avançado, MLflow, MLP (CUDA) e LNN (CUDA)."""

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
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVR

from desafio_final_iam.lnn_models import LNNRegressor, TorchMLPRegressor
from desafio_final_iam.mlflow_utils import flatten_params, setup_mlflow

optuna.logging.set_verbosity(optuna.logging.WARNING)
logger = logging.getLogger(__name__)

BASE_FEATURES = ["AT", "V", "AP", "RH"]
TARGET_COL = "PE"


def add_thermodynamic_features_b(df: pd.DataFrame) -> pd.DataFrame:
    """Adiciona features termodinâmicas (densidade do ar via gás ideal e acoplamento AT*V)."""
    out = df[BASE_FEATURES].copy()
    out["AirDensity_Proxy"] = out["AP"] / (out["AT"] + 273.15)
    out["AT_x_V"] = out["AT"] * out["V"]
    return out


def _make_scaler(name: str):
    return RobustScaler() if name == "robust" else StandardScaler()


def _build_eixo_b_pipeline(
    model_name: str,
    params: dict[str, Any],
    random_state: int,
    epochs_override: int | None = None,
) -> Pipeline:
    scaler = _make_scaler(params.get("scaler", "standard"))
    if model_name == "RidgeLinear":
        reg = Ridge(alpha=float(params["alpha"]))
    elif model_name == "KNN":
        reg = KNeighborsRegressor(
            n_neighbors=int(params["n_neighbors"]),
            weights=params["weights"],
            metric=params["metric"],
            p=int(params.get("p", 2)),
            n_jobs=-1,
        )
    elif model_name == "RandomForest":
        reg = RandomForestRegressor(
            n_estimators=int(params["n_estimators"]),
            max_depth=int(params["max_depth"]),
            min_samples_split=int(params["min_samples_split"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
            max_features=params["max_features"],
            random_state=random_state,
            n_jobs=-1,
        )
    elif model_name == "SVR_RBF":
        reg = SVR(
            C=float(params["C"]),
            epsilon=float(params["epsilon"]),
            gamma=params["gamma"] if params["gamma"] in ("scale", "auto") else float(params["gamma"]),
            kernel="rbf",
        )
    elif model_name == "MLP":
        n_layers = int(params["n_layers"])
        hidden_dims = tuple(int(params[f"hidden_{i}"]) for i in range(1, n_layers + 1))
        reg = TorchMLPRegressor(
            hidden_dims=hidden_dims,
            activation=params["activation"],
            dropout=float(params["dropout"]),
            use_batchnorm=bool(params["use_batchnorm"]),
            lr=float(params["lr"]),
            weight_decay=float(params["weight_decay"]),
            batch_size=int(params["batch_size"]),
            epochs=int(epochs_override or params.get("epochs", 40)),
            random_state=random_state,
        )
    elif model_name == "LNN":
        reg = LNNRegressor(
            units=int(params["units"]),
            wiring_type=params["wiring_type"],
            backbone_layers=int(params.get("backbone_layers", 2)),
            backbone_dropout=float(params.get("backbone_dropout", 0.0)),
            lr=float(params["lr"]),
            weight_decay=float(params["weight_decay"]),
            batch_size=int(params["batch_size"]),
            epochs=int(epochs_override or params.get("epochs", 40)),
            random_state=random_state,
        )
    else:
        raise ValueError(f"Modelo desconhecido: {model_name}")
    return Pipeline([("scaler", scaler), ("reg", reg)])


def _suggest_eixo_b_params(model_name: str, trial: optuna.Trial) -> dict[str, Any]:
    scaler = trial.suggest_categorical("scaler", ["standard", "robust"])
    if model_name == "RidgeLinear":
        return {
            "scaler": scaler,
            "alpha": trial.suggest_float("alpha", 1e-4, 200.0, log=True),
        }
    if model_name == "KNN":
        metric = trial.suggest_categorical("metric", ["euclidean", "manhattan", "minkowski"])
        p = trial.suggest_int("p", 1, 3) if metric == "minkowski" else 2
        return {
            "scaler": scaler,
            "n_neighbors": trial.suggest_int("n_neighbors", 2, 35),
            "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
            "metric": metric,
            "p": p,
        }
    if model_name == "RandomForest":
        return {
            "scaler": "standard",
            "n_estimators": trial.suggest_int("n_estimators", 100, 450, step=50),
            "max_depth": trial.suggest_int("max_depth", 6, 35),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 12),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 6),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.6, 0.8, None]),
        }
    if model_name == "SVR_RBF":
        gamma_mode = trial.suggest_categorical("gamma_mode", ["scale", "float"])
        gamma = "scale" if gamma_mode == "scale" else trial.suggest_float("gamma_val", 1e-3, 1.5, log=True)
        return {
            "scaler": scaler,
            "C": trial.suggest_float("C", 1.0, 300.0, log=True),
            "epsilon": trial.suggest_float("epsilon", 0.01, 1.5, log=True),
            "gamma": gamma,
        }
    if model_name == "MLP":
        n_layers = trial.suggest_int("n_layers", 2, 3)
        p = {
            "scaler": scaler,
            "n_layers": n_layers,
            "activation": trial.suggest_categorical("activation", ["relu", "silu", "gelu"]),
            "dropout": trial.suggest_float("dropout", 0.0, 0.25),
            "use_batchnorm": trial.suggest_categorical("use_batchnorm", [True, False]),
            "lr": trial.suggest_float("lr", 5e-4, 1.5e-2, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [128, 256, 512]),
        }
        for i in range(1, n_layers + 1):
            p[f"hidden_{i}"] = trial.suggest_categorical(f"hidden_{i}", [32, 64, 128, 256])
        return p
    if model_name == "LNN":
        wiring = trial.suggest_categorical("wiring_type", ["autoncp", "fully_connected"])
        return {
            "scaler": scaler,
            "wiring_type": wiring,
            "units": trial.suggest_categorical("units", [24, 32, 48, 64, 96]),
            "backbone_layers": trial.suggest_int("backbone_layers", 1, 2) if wiring == "fully_connected" else 1,
            "backbone_dropout": trial.suggest_float("backbone_dropout", 0.0, 0.2) if wiring == "fully_connected" else 0.0,
            "lr": trial.suggest_float("lr", 1e-3, 1.5e-2, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [128, 256, 512]),
        }
    raise ValueError(model_name)


def prepare_eixo_b_data(
    ccpp_raw: pd.DataFrame,
    test_size: float,
    random_state: int,
    reporting_dir: str,
) -> dict[str, Any]:
    """Remove duplicatas antes do split (anti-leakage), gera EDA física e divide treino/teste."""
    rep_dir = Path(reporting_dir)
    rep_dir.mkdir(parents=True, exist_ok=True)

    n_raw = len(ccpp_raw)
    df = ccpp_raw.drop_duplicates().reset_index(drop=True)
    n_dedup = len(df)
    logger.info("[Eixo B] Removidas %d linhas duplicadas (%d -> %d).", n_raw - n_dedup, n_raw, n_dedup)

    corr = df[BASE_FEATURES + [TARGET_COL]].corr()
    fig, ax = plt.subplots(figsize=(6.5, 5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Eixo B (CCPP) — Correlação de Pearson")
    fig.tight_layout()
    fig.savefig(rep_dir / "eixo_b_eda_corr.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(df["AT"], df["PE"], s=8, alpha=0.35, c="#2563eb")
    axes[0].set_xlabel("Temperatura Ambiente AT (°C)")
    axes[0].set_ylabel("Potência Líquida PE (MW)")
    axes[0].set_title("Ciclo Brayton: AT vs PE")
    axes[0].grid(True, alpha=0.3)

    axes[1].scatter(df["V"], df["PE"], s=8, alpha=0.35, c="#059669")
    axes[1].set_xlabel("Vácuo no Condensador V (cm Hg)")
    axes[1].set_ylabel("Potência Líquida PE (MW)")
    axes[1].set_title("Ciclo Rankine: V vs PE")
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(rep_dir / "eixo_b_eda_scatter.png", dpi=140)
    plt.close(fig)

    X_base = df[BASE_FEATURES].copy()
    X_fe = add_thermodynamic_features_b(df)
    y = df[TARGET_COL].astype(float).to_numpy()

    idx = np.arange(len(df))
    idx_train, idx_test = train_test_split(idx, test_size=test_size, random_state=random_state)

    return {
        "X_train_base": X_base.iloc[idx_train].reset_index(drop=True),
        "X_test_base": X_base.iloc[idx_test].reset_index(drop=True),
        "X_train_fe": X_fe.iloc[idx_train].reset_index(drop=True),
        "X_test_fe": X_fe.iloc[idx_test].reset_index(drop=True),
        "y_train": y[idx_train],
        "y_test": y[idx_test],
        "duplicates_removed": n_raw - n_dedup,
    }


def tune_eixo_b_optuna(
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
        experiment_name=mlflow_params["experiment_eixo_b"],
        tracking_uri=mlflow_params["tracking_uri"],
        artifact_location=mlflow_params.get("artifact_location"),
    )

    X_train_fe = data_bundle["X_train_fe"]
    y_train = data_bundle["y_train"]
    storage = optuna_params.get("storage")

    model_specs = [
        ("RidgeLinear", int(optuna_params["n_trials_fast"])),
        ("KNN", int(optuna_params["n_trials_fast"])),
        ("RandomForest", int(optuna_params["n_trials_medium"])),
        ("SVR_RBF", int(optuna_params["n_trials_medium"])),
        ("MLP", int(optuna_params["n_trials_neural"])),
        ("LNN", int(optuna_params["n_trials_neural"])),
    ]

    best_params_out: dict[str, Any] = {}
    histories: dict[str, list[float]] = {}

    for model_name, n_trials in model_specs:
        logger.info("[Eixo B | Optuna] Buscando hiperparâmetros para %s (%d trials)...", model_name, n_trials)
        is_neural = model_name in ("MLP", "LNN")
        n_splits = 3 if (is_neural or model_name == "SVR_RBF") else cv_folds
        cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        epochs_tune = (
            int(neural_params["mlp_epochs_tune"]) if model_name == "MLP" else int(neural_params["lnn_epochs_tune"])
        )

        def objective(trial: optuna.Trial) -> float:
            params = _suggest_eixo_b_params(model_name, trial)
            fold_scores: list[float] = []
            for step, (tr_idx, va_idx) in enumerate(cv.split(X_train_fe, y_train)):
                pipe = _build_eixo_b_pipeline(
                    model_name,
                    params,
                    random_state=random_state,
                    epochs_override=epochs_tune if is_neural else None,
                )
                pipe.fit(X_train_fe.iloc[tr_idx], y_train[tr_idx])
                preds = pipe.predict(X_train_fe.iloc[va_idx])
                score = float(root_mean_squared_error(y_train[va_idx], preds))
                fold_scores.append(score)
                trial.report(float(np.mean(fold_scores)), step=step)
                if trial.should_prune():
                    raise optuna.TrialPruned()
            return float(np.mean(fold_scores))

        study_name = f"eixo_b_{model_name.lower()}_v2"
        study = optuna.create_study(
            study_name=study_name,
            storage=storage,
            load_if_exists=True,
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=random_state, multivariate=True),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
        )
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

        bp = dict(study.best_params)
        if model_name == "SVR_RBF":
            bp["gamma"] = "scale" if bp.pop("gamma_mode", "scale") == "scale" else bp.pop("gamma_val")

        best_params_out[model_name] = {
            "best_cv_rmse_mw": round(float(study.best_value), 4),
            "n_trials": n_trials,
            "n_pruned": sum(1 for t in study.trials if t.state == optuna.trial.TrialState.PRUNED),
            "params": bp,
        }
        histories[model_name] = [
            float(t.value) for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None
        ]
        logger.info("[Eixo B | Optuna] %s -> Melhor CV RMSE = %.4f MW", model_name, study.best_value)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2))
    for ax, (mname, vals) in zip(axes.flat, histories.items()):
        xs = np.arange(1, len(vals) + 1)
        best_so_far = np.minimum.accumulate(vals) if vals else []
        ax.scatter(xs, vals, s=18, alpha=0.55, label="Trial CV RMSE", color="#059669")
        ax.plot(xs, best_so_far, color="#ef4444", lw=2, label=f"Melhor ({min(vals):.3f} MW)")
        ax.set_title(f"{mname} ({len(vals)} completos)")
        ax.set_xlabel("Trial")
        ax.set_ylabel("CV RMSE (MW)")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    fig.suptitle("Eixo B — Calibração de Hiperparâmetros com Optuna (TPE Multivariado)", fontsize=13)
    fig.tight_layout()
    fig.savefig(rep_dir / "eixo_b_optuna_history.png", dpi=140)
    plt.close(fig)

    with mlflow.start_run(run_name="EixoB_Optuna_Search_Summary"):
        for mname, info in best_params_out.items():
            mlflow.log_metric(f"optuna_best_cv_rmse_{mname}", info["best_cv_rmse_mw"])
        mlflow.log_artifact(str(rep_dir / "eixo_b_optuna_history.png"), artifact_path="optuna")

    return best_params_out


def _benchmark_inference_ms(model: Pipeline, X_sample: pd.DataFrame) -> float:
    t0 = time.perf_counter()
    _ = model.predict(X_sample)
    return ((time.perf_counter() - t0) * 1000.0) / max(len(X_sample), 1)


def _model_size_kb(model: Any) -> float:
    return len(pickle.dumps(model)) / 1024.0


def train_eval_eixo_b(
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
        experiment_name=mlflow_params["experiment_eixo_b"],
        tracking_uri=mlflow_params["tracking_uri"],
        artifact_location=mlflow_params.get("artifact_location"),
    )

    X_train_base = data_bundle["X_train_base"]
    X_train_fe = data_bundle["X_train_fe"]
    X_test_fe = data_bundle["X_test_fe"]
    y_train = data_bundle["y_train"]
    y_test = data_bundle["y_test"]

    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    fe_pipe_base = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=1.0))])
    fe_pipe_new = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=1.0))])
    rmse_base = float(-cross_val_score(fe_pipe_base, X_train_base, y_train, cv=cv, scoring="neg_root_mean_squared_error").mean())
    rmse_fe = float(-cross_val_score(fe_pipe_new, X_train_fe, y_train, cv=cv, scoring="neg_root_mean_squared_error").mean())

    with mlflow.start_run(run_name="EixoB_FeatureEngineering_Ablation"):
        mlflow.log_metrics({"cv_rmse_base_4_sensors": rmse_base, "cv_rmse_with_thermo_fe": rmse_fe, "delta_rmse": rmse_fe - rmse_base})
        mlflow.log_artifact(str(rep_dir / "eixo_b_eda_corr.png"), artifact_path="eda")
        mlflow.log_artifact(str(rep_dir / "eixo_b_eda_scatter.png"), artifact_path="eda")

    results: list[dict[str, Any]] = []
    fitted_models: dict[str, Pipeline] = {}
    preds_map: dict[str, np.ndarray] = {}

    for model_name, info in best_params_bundle.items():
        params = info["params"]
        epochs_final = None
        if model_name == "MLP":
            epochs_final = int(neural_params["mlp_epochs_final"])
        elif model_name == "LNN":
            epochs_final = int(neural_params["lnn_epochs_final"])

        best_pipe = _build_eixo_b_pipeline(
            model_name, params, random_state=random_state, epochs_override=epochs_final
        )
        t_fit0 = time.perf_counter()
        best_pipe.fit(X_train_fe, y_train)
        fit_time_s = time.perf_counter() - t_fit0

        y_pred = best_pipe.predict(X_test_fe)
        r2 = float(r2_score(y_test, y_pred))
        mae = float(mean_absolute_error(y_test, y_pred))
        rmse = float(root_mean_squared_error(y_test, y_pred))
        inf_ms = _benchmark_inference_ms(best_pipe, X_test_fe)
        size_kb = _model_size_kb(best_pipe)

        fitted_models[model_name] = best_pipe
        preds_map[model_name] = y_pred

        with mlflow.start_run(run_name=f"EixoB_Final_{model_name}"):
            mlflow.log_params(flatten_params(params))
            mlflow.log_param("model_family", model_name)
            mlflow.log_param("optuna_trials", info["n_trials"])
            mlflow.log_metrics(
                {
                    "cv_rmse_best": float(info["best_cv_rmse_mw"]),
                    "test_r2": r2,
                    "test_mae_mw": mae,
                    "test_rmse_mw": rmse,
                    "fit_time_s": fit_time_s,
                    "inference_ms_per_sample": inf_ms,
                    "model_size_kb": size_kb,
                }
            )

        results.append(
            {
                "model": model_name,
                "cv_rmse_mw": float(info["best_cv_rmse_mw"]),
                "test_r2": round(r2, 5),
                "test_mae_mw": round(mae, 4),
                "test_rmse_mw": round(rmse, 4),
                "fit_time_s": round(fit_time_s, 3),
                "inference_ms_per_sample": round(inf_ms, 5),
                "model_size_kb": round(size_kb, 2),
                "best_params": str(params),
            }
        )

    metrics_df = pd.DataFrame(results).sort_values("test_rmse_mw", ascending=True).reset_index(drop=True)
    best_model_name = str(metrics_df.iloc[0]["model"])
    best_model = fitted_models[best_model_name]
    with open(mod_dir / "eixo_b_best_model.pkl", "wb") as f:
        pickle.dump(best_model, f)

    plot_models = list(dict.fromkeys([best_model_name, "MLP", "LNN"]))
    fig, axes = plt.subplots(1, len(plot_models), figsize=(5.2 * len(plot_models), 4.6))
    if len(plot_models) == 1:
        axes = [axes]
    lims = [float(y_test.min()) - 2, float(y_test.max()) + 2]
    for ax, mname in zip(axes, plot_models):
        yp = preds_map[mname]
        ax.scatter(y_test, yp, s=10, alpha=0.4, c="#2563eb")
        ax.plot(lims, lims, "r--", lw=1.8, label="Ideal (45°)")
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_xlabel("PE Real (MW)")
        ax.set_ylabel("PE Predito (MW)")
        ax.set_title(f"{mname} (RMSE={root_mean_squared_error(y_test, yp):.2f} MW)")
        ax.legend()
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(rep_dir / "eixo_b_real_vs_pred.png", dpi=140)
    plt.close(fig)

    best_pred = preds_map[best_model_name]
    residuals = y_test - best_pred
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(best_pred, residuals, s=10, alpha=0.4, c="#7c3aed")
    axes[0].axhline(0, color="red", ls="--", lw=1.5)
    axes[0].set_xlabel("PE Predito (MW)")
    axes[0].set_ylabel("Resíduo (Real - Predito) [MW]")
    axes[0].set_title(f"Homocedasticidade dos Resíduos ({best_model_name})")
    axes[0].grid(True, alpha=0.3)

    sns.histplot(residuals, bins=35, kde=True, ax=axes[1], color="#7c3aed")
    axes[1].axvline(0, color="red", ls="--", lw=1.5)
    axes[1].set_xlabel("Resíduo (MW)")
    axes[1].set_title("Distribuição dos Resíduos")
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(rep_dir / "eixo_b_residuals.png", dpi=140)
    plt.close(fig)

    with mlflow.start_run(run_name="EixoB_Final_Summary_Artifacts"):
        mlflow.log_param("best_model", best_model_name)
        mlflow.log_artifact(str(rep_dir / "eixo_b_real_vs_pred.png"), artifact_path="evaluation")
        mlflow.log_artifact(str(rep_dir / "eixo_b_residuals.png"), artifact_path="evaluation")
        mlflow.log_artifact(str(mod_dir / "eixo_b_best_model.pkl"), artifact_path="models")

    summary = {
        "best_model": best_model_name,
        "duplicates_removed": int(data_bundle["duplicates_removed"]),
        "fe_ablation_cv_rmse_base": round(rmse_base, 4),
        "fe_ablation_cv_rmse_thermo": round(rmse_fe, 4),
        "best_test_r2": float(metrics_df.iloc[0]["test_r2"]),
        "best_test_mae_mw": float(metrics_df.iloc[0]["test_mae_mw"]),
        "best_test_rmse_mw": float(metrics_df.iloc[0]["test_rmse_mw"]),
    }
    return metrics_df, summary
