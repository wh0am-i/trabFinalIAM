"""Utilitários de integração com o MLflow local em ~/meus_projetos_IA/mlflow."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import mlflow


def setup_mlflow(
    experiment_name: str,
    tracking_uri: str,
    artifact_location: str | None = None,
) -> str:
    """Configura o MLflow apontando para o servidor/banco local do projeto."""
    uri = os.environ.get("MLFLOW_TRACKING_URI", tracking_uri)
    if uri.startswith("sqlite:///"):
        db_path = Path(uri.replace("sqlite:///", "", 1))
        db_path.parent.mkdir(parents=True, exist_ok=True)
    if artifact_location and artifact_location.startswith("file://"):
        Path(artifact_location.replace("file://", "", 1)).mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(uri)
    exp = mlflow.get_experiment_by_name(experiment_name)
    if exp is None:
        exp_id = mlflow.create_experiment(
            name=experiment_name,
            artifact_location=artifact_location,
        )
    else:
        exp_id = exp.experiment_id
    mlflow.set_experiment(experiment_name)
    return exp_id


def flatten_params(params: dict[str, Any], prefix: str = "") -> dict[str, str]:
    """Achata dicionário de hiperparâmetros para logging seguro no MLflow."""
    out: dict[str, str] = {}
    for k, v in params.items():
        key = f"{prefix}{k}" if not prefix else f"{prefix}.{k}"
        if isinstance(v, dict):
            out.update(flatten_params(v, key))
        else:
            out[key] = str(v)
    return out

