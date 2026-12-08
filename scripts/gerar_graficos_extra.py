"""Gera gráficos complementares de curvas de treino (MLP vs LNN na GPU) e trade-offs Edge AI."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from desafio_final_iam.pipelines.eixo_a_occupancy.nodes import (
    _build_eixo_a_pipeline,
    add_physical_features_a,
)
from desafio_final_iam.pipelines.eixo_b_ccpp.nodes import (
    _build_eixo_b_pipeline,
    add_thermodynamic_features_b,
)
from sklearn.model_selection import train_test_split

REP = ROOT / "data" / "08_reporting"
DATA = ROOT / "data" / "02_intermediate"
BEST = ROOT / "data" / "05_model_input"


def make_neural_loss_curves() -> None:
    # Eixo A
    df_a = pd.read_csv(DATA / "datatraining.csv")
    X_a = add_physical_features_a(df_a)
    y_a = df_a["Occupancy"].astype(int).to_numpy()
    Xa_tr, _, ya_tr, _ = train_test_split(X_a, y_a, test_size=0.2, random_state=42, stratify=y_a)
    bp_a = json.loads((BEST / "eixo_a_best_params.json").read_text())

    mlp_a = _build_eixo_a_pipeline("MLP", bp_a["MLP"]["params"], random_state=42, epochs_override=80)
    mlp_a.fit(Xa_tr, ya_tr)
    lnn_a = _build_eixo_a_pipeline("LNN", bp_a["LNN"]["params"], random_state=42, epochs_override=80)
    lnn_a.fit(Xa_tr, ya_tr)

    # Eixo B
    df_b = pd.read_csv(DATA / "ccpp.csv").drop_duplicates().reset_index(drop=True)
    X_b = add_thermodynamic_features_b(df_b)
    y_b = df_b["PE"].astype(float).to_numpy()
    Xb_tr, _, yb_tr, _ = train_test_split(X_b, y_b, test_size=0.2, random_state=42)
    bp_b = json.loads((BEST / "eixo_b_best_params.json").read_text())

    mlp_b = _build_eixo_b_pipeline("MLP", bp_b["MLP"]["params"], random_state=42, epochs_override=80)
    mlp_b.fit(Xb_tr, yb_tr)
    lnn_b = _build_eixo_b_pipeline("LNN", bp_b["LNN"]["params"], random_state=42, epochs_override=80)
    lnn_b.fit(Xb_tr, yb_tr)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ep = np.arange(1, 81)

    axes[0].plot(ep, mlp_a.named_steps["clf"].loss_curve_, lw=2.3, color="#2563eb", label="MLP (PyTorch CUDA)")
    axes[0].plot(ep, lnn_a.named_steps["clf"].loss_curve_, lw=2.3, color="#ea580c", label="LNN CfC (PyTorch CUDA)")
    axes[0].set_title("Eixo A (Occupancy) — Convergência BCE Loss (80 épocas)")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("BCEWithLogits Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(ep, mlp_b.named_steps["reg"].loss_curve_, lw=2.3, color="#2563eb", label="MLP (PyTorch CUDA)")
    axes[1].plot(ep, lnn_b.named_steps["reg"].loss_curve_, lw=2.3, color="#ea580c", label="LNN CfC (PyTorch CUDA)")
    axes[1].set_title("Eixo B (CCPP) — Convergência MSE Loss Normalizado (80 épocas)")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("MSE Loss (alvo padronizado)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(REP / "neural_training_curves.png", dpi=150)
    plt.close(fig)


def make_eixo_a_tradeoff() -> None:
    df = pd.read_csv(REP / "eixo_a_metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # Painel 1: F1 Interno vs Generalização Temporal (OOT1 e OOT2)
    x = np.arange(len(df))
    w = 0.26
    axes[0].bar(x - w, df["test_f1"], w, label="Teste Interno (80/20)", color="#2563eb")
    axes[0].bar(x, df["oot1_f1"], w, label="OOT 1 (datatest)", color="#10b981")
    axes[0].bar(x + w, df["oot2_f1"], w, label="OOT 2 (datatest2)", color="#f59e0b")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df["model"], rotation=20, ha="right")
    axes[0].set_ylim(0.75, 1.02)
    axes[0].set_ylabel("F1-Score")
    axes[0].set_title("Eixo A — Teste Interno vs Generalização Temporal (OOT)")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, axis="y", alpha=0.3)

    # Painel 2: Pareto Latência vs Test F1 (tamanho = KB)
    colors = ["#2563eb", "#059669", "#ea580c", "#7c3aed", "#dc2626", "#475569"]
    offsets_a = {
        "MLP": (10, -14),
        "LNN": (12, -4),
        "RandomForest": (-95, -28),
        "KNN": (-55, -28),
        "SVM_RBF": (8, -6),
        "LogisticRegression": (8, 4),
    }
    for i, row in df.iterrows():
        size = max(60, min(800, np.sqrt(row["model_size_kb"]) * 20))
        axes[1].scatter(
            row["inference_ms_per_sample"],
            row["test_f1"],
            s=size,
            alpha=0.75,
            color=colors[i % len(colors)],
            edgecolors="black",
            lw=0.8,
        )
        dx, dy = offsets_a.get(row["model"], (6, 4))
        axes[1].annotate(
            f"{row['model']}\n({row['model_size_kb']:.0f} KB)",
            (row["inference_ms_per_sample"], row["test_f1"]),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8,
        )
    axes[1].set_xscale("log")
    axes[1].set_xlim(df["inference_ms_per_sample"].min() * 0.65, df["inference_ms_per_sample"].max() * 1.8)
    axes[1].set_ylim(df["test_f1"].min() - 0.002, df["test_f1"].max() + 0.002)
    axes[1].set_xlabel("Latência de Inferência (ms / amostra) — escala log")
    axes[1].set_ylabel("Test F1-Score")
    axes[1].set_title("Eixo A — Trade-off Edge AI (Acurácia × Latência × Memória)")
    axes[1].grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    fig.savefig(REP / "eixo_a_tradeoff_edge.png", dpi=150)
    plt.close(fig)


def make_eixo_b_tradeoff() -> None:
    df = pd.read_csv(REP / "eixo_b_metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # Painel 1: RMSE e MAE em MW
    x = np.arange(len(df))
    w = 0.35
    axes[0].bar(x - w / 2, df["test_rmse_mw"], w, label="RMSE (MW)", color="#2563eb")
    axes[0].bar(x + w / 2, df["test_mae_mw"], w, label="MAE (MW)", color="#10b981")
    for i, row in df.iterrows():
        axes[0].text(i - w / 2, row["test_rmse_mw"] + 0.08, f"{row['test_rmse_mw']:.2f}", ha="center", fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df["model"], rotation=20, ha="right")
    axes[0].set_ylabel("Erro em Megawatts (MW) — menor é melhor")
    axes[0].set_title("Eixo B — Comparativo de Erro Industrial (RMSE & MAE)")
    axes[0].legend()
    axes[0].grid(True, axis="y", alpha=0.3)

    # Painel 2: Pareto Tamanho (KB, log) vs RMSE (MW)
    colors = ["#2563eb", "#059669", "#ea580c", "#7c3aed", "#dc2626", "#475569"]
    offsets_b = {
        "RidgeLinear": (10, -14),
        "MLP": (-78, -22),
        "LNN": (10, -12),
        "SVR_RBF": (10, 4),
        "KNN": (10, -12),
        "RandomForest": (-92, 10),
    }
    for i, row in df.iterrows():
        axes[1].scatter(
            row["model_size_kb"],
            row["test_rmse_mw"],
            s=140,
            alpha=0.82,
            color=colors[i % len(colors)],
            edgecolors="black",
            lw=0.8,
        )
        dx, dy = offsets_b.get(row["model"], (6, 4))
        axes[1].annotate(
            f"{row['model']}\n({row['inference_ms_per_sample']:.4f} ms)",
            (row["model_size_kb"], row["test_rmse_mw"]),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8,
        )
    axes[1].set_xscale("log")
    axes[1].set_xlim(df["model_size_kb"].min() * 0.5, df["model_size_kb"].max() * 3.0)
    axes[1].set_ylim(df["test_rmse_mw"].min() - 0.08, df["test_rmse_mw"].max() + 0.12)
    axes[1].set_xlabel("Tamanho Serializado do Modelo (KB) — escala log")
    axes[1].set_ylabel("Test RMSE (MW) — menor é melhor")
    axes[1].set_title("Eixo B — Trade-off Embarque (RMSE × Memória × Latência)")
    axes[1].grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    fig.savefig(REP / "eixo_b_tradeoff_edge.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    make_neural_loss_curves()
    make_eixo_a_tradeoff()
    make_eixo_b_tradeoff()
    print("Gráficos complementares gerados com sucesso!")
