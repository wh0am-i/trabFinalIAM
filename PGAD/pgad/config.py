import hashlib
import importlib.metadata as md
import json
import sys

import numpy as np
import torch

from .data import GAP, HOME
from .features import VIEWS
from .io import key
from .models import CLASSIC, COMPOSITE, NEURAL
from .synthetic import METHODS


def load(profile, overrides):
    profiles = json.loads((HOME / "config/profiles.json").read_text())
    cfg = dict(smoke=False, **profiles["base"])
    cfg.update(profiles[profile])
    unknown = set(overrides) - cfg.keys()
    if unknown:
        raise ValueError(f"Unknown config keys {unknown}")
    cfg.update(overrides)
    for k in (
        "folds",
        "epochs",
        "trees",
        "trials",
        "batch",
        "benchmark_reps",
        "torch_threads",
        "workers",
        "gen_epochs",
        "diffusion_steps",
    ):
        if type(cfg[k]) != int or cfg[k] < 1:
            raise ValueError(k)
    if (
        cfg["folds"] < 2
        or cfg["loader_workers"] < 0
        or not 0 < cfg["vram_fraction"] <= 1
    ):
        raise ValueError("Invalid folds, workers or VRAM fraction")
    if not cfg["windows"] or min(cfg["windows"]) < 2:
        raise ValueError("A window requires at least two readings")
    cfg["gap"] = max(GAP, max(cfg["windows"]) - 1)
    if not cfg["ratios"] or any(not np.isfinite(p) or p < 0 for p in cfg["ratios"]):
        raise ValueError("Invalid synthetic ratio")
    if not cfg["seeds"] or not cfg["models"] or not cfg["methods"] or not cfg["views"]:
        raise ValueError("Empty candidate set")
    if set(cfg["models"]) - set(CLASSIC + NEURAL + COMPOSITE) or set(
        cfg["views"]
    ) - set(VIEWS):
        raise ValueError("Unknown model or view")
    if any(set(m.split("+")) - METHODS for m in cfg["methods"]):
        raise ValueError("Unknown generator")
    if min(cfg["fp_cost"], cfg["fn_cost"]) < 0:
        raise ValueError("Negative industrial cost")
    if cfg["seconds"] is not None and cfg["seconds"] <= 0:
        raise ValueError("seconds must be positive or null")
    if not cfg["teachers"] or any(
        set(n.split("+")) - set(CLASSIC + ["moe", "residual"]) for n in cfg["teachers"]
    ):
        raise ValueError("Unknown or empty teacher list")
    if set(cfg["temporal_models"]) - set(
        CLASSIC + ["mlp", "residual", "moe", "rbf", "tabm", "kan"]
    ):
        raise ValueError("Unsupported temporal summary family")
    if cfg["device"] not in {"cpu", "cuda"}:
        raise ValueError("Choose cpu or cuda explicitly")
    if cfg["device"] == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA requested but unavailable. Check driver and installed torch wheel."
            )
        torch.cuda.set_per_process_memory_fraction(cfg["vram_fraction"])
    torch.set_num_threads(cfg["torch_threads"])
    return cfg


def provenance():
    libs = [
        "torch",
        "numpy",
        "pandas",
        "optuna",
        "scikit-learn",
        "scipy",
        "catboost",
        "lightgbm",
        "ctgan",
        "tabm",
        "ncps",
        "xgboost",
        "xgboost-cpu",
    ]
    versions = {}
    for lib in libs:
        try:
            versions[lib] = md.version(lib)
        except md.PackageNotFoundError:
            pass
    code = {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest()
        for f in sorted((HOME / "pgad").glob("*.py"))
    }
    legacy_files = [
        HOME.parent / "src/desafio_final_iam/lnn_models.py",
        *(HOME.parent / "data/05_model_input").glob("*_best_params.json"),
    ]
    for path in legacy_files:
        code[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(code=key(code), python=sys.version.split()[0], versions=versions)


def spec_for(task, model, cfg, trial=None, control="physical"):
    seq = model == "gru" or (model == "lnn" and task == "occupancy")
    view = "sequence" if seq else control
    if model == "hybrid":
        view = "physical"
    s = dict(
        model=model,
        view=view,
        method="local",
        ratio=0.0,
        window=cfg["windows"][0],
        scaler="standard",
        trees=cfg["trees"],
        epochs=cfg["epochs"],
        monotone=False,
        depth=6,
        leaf=2,
        boost_lr=0.08,
        C=2.0,
        alpha=1.0,
        gamma="scale",
        epsilon=0.1,
        neighbors=5,
        width=32,
        lr=0.002,
        decay=0.0001,
        dropout=0.05,
        loss="bce" if task == "occupancy" else "mse",
        student="residual",
        teachers=cfg["teachers"][0],
        soft_weight=0.5,
        physics_weight=0.1 if model == "pgad" else 0.0,
    )
    if trial is None:
        return s
    choose = trial.suggest_categorical
    if not seq and model != "hybrid":
        opts = [
            v
            for v in cfg["views"]
            if v != "sequence"
            and (v != "temporal" or task == "occupancy" and model not in COMPOSITE)
        ]
        s["view"] = choose("view", opts)
    if s["view"] in {"temporal", "sequence"}:
        s["window"] = choose("window", cfg["windows"])
    else:
        s["ratio"] = choose("ratio", cfg["ratios"])
        if s["ratio"]:
            methods = [
                m
                for m in cfg["methods"]
                if task == "occupancy" or "smote" not in m.split("+")
            ]
            s["method"] = choose("method", methods)
    s["scaler"] = choose("scaler", ["standard", "robust"])
    if model in {"rf", "extra", "lgbm", "xgb", "cat", *COMPOSITE}:
        s["depth"] = trial.suggest_int("depth", 3, 10)
        s["trees"] = choose("trees", sorted({max(1, cfg["trees"] // 2), cfg["trees"]}))
    if model in {"rf", "extra", *COMPOSITE}:
        s["leaf"] = trial.suggest_int("leaf", 1, 8)
    if model in {"lgbm", "xgb", "cat", *COMPOSITE}:
        s["boost_lr"] = trial.suggest_float("boost_lr", 0.015, 0.2, log=True)
    if model == "lgbm" and task == "ccpp" and s["view"] == "raw":
        s["monotone"] = choose("monotone", [False, True])
    if model == "svm" or model == "linear" and task == "occupancy":
        s["C"] = trial.suggest_float("C", 0.05, 300, log=True)
    if model in {"linear", "hybrid"} and task == "ccpp":
        s["alpha"] = trial.suggest_float("alpha", 0.001, 50, log=True)
    if model == "svm":
        s["gamma"] = trial.suggest_float("gamma", 0.0001, 2, log=True)
    if model == "svm" and task == "ccpp":
        s["epsilon"] = trial.suggest_float("epsilon", 0.01, 1, log=True)
    if model == "knn":
        s["neighbors"] = trial.suggest_int("neighbors", 2, 25)
    if model in NEURAL + ["pgad", "skmlp"]:
        s["width"] = choose(
            "width", [16, 32, 64] if model == "pgad" else [16, 32, 64, 128]
        )
        s["lr"] = trial.suggest_float("lr", 0.0003, 0.012, log=True)
        s["decay"] = trial.suggest_float("decay", 1e-6, 0.01, log=True)
        s["epochs"] = choose(
            "epochs", sorted({max(1, cfg["epochs"] // 2), cfg["epochs"]})
        )
    if model in NEURAL + ["pgad"]:
        s["dropout"] = trial.suggest_float("dropout", 0, 0.3)
        s["loss"] = choose(
            "loss", ["bce", "focal"] if task == "occupancy" else ["mse", "huber"]
        )
    if model in COMPOSITE:
        s["teachers"] = choose("teachers", cfg["teachers"])
    if model == "pgad":
        s["student"] = choose("student", ["mlp", "residual", "rbf"])
        s["physics_weight"] = choose("physics_weight", [0.0, 0.05, 0.2, 0.5])
        s["soft_weight"] = choose("soft_weight", [0.1, 0.5, 1.0, 2.0])
    return s
