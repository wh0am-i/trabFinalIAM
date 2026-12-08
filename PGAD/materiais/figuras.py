"""Publication figures for comparisons most relevant to the academic presentation."""

import matplotlib
import numpy as np
import pandas as pd

from .resultados import REPORTS, chosen, score_label

matplotlib.use("Agg")
from matplotlib import pyplot as plt

COLORS = {"raw": "#2563eb", "physical": "#047857", "polynomial": "#a7391e",
          "nonlinear": "#8a53a9", "temporal": "#805900", "sequence": "#805900"}



def grouped_figure(task, directory):
    diagnostic = task["grouped_validation"]
    values = diagnostic["results"]
    fine = chosen(task)["board"]
    comparable = {row["family"]: row["selection_loss"] for row in fine}
    for stage in ("etapa3", "etapa4"):
        comparable.update({row["family"]: row["selection_loss"]
                           for row in task["studies"].get(stage, {}).get("board", [])})
    labels = list(values)
    common = [comparable[label.split()[0]] if label.split()[0] in comparable else
              task["studies"]["etapa2-refino"]["board"][0]["selection_loss"] for label in labels]
    grouped = [measured["rmse"] for measured in values.values()]
    fig, ax = plt.subplots(figsize=(7.6, 4.3), layout="constrained")
    center = np.arange(len(labels))
    for shift, data, color, label in [
        (-0.18, common, "#087f76", "Cinco folds embaralhados"),
        (0.18, grouped, "#2563eb", "Níveis de vácuo disjuntos"),
    ]:
        bars = ax.bar(center + shift, data, width=0.34, color=color, label=label)
        ax.bar_label(bars, labels=[f"{x:.3f}".replace(".", ",") for x in data], padding=3)
    ax.set(xticks=center, xticklabels=labels, ylabel="RMSE OOF (MW)",
           title="Sensibilidade a níveis de vácuo ausentes do treino")
    ax.set_ylim(0, 1.20 * max(grouped + common))
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.18)
    ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(directory / "vacuo_validacao_agrupada.png", dpi=180)
    plt.close(fig)



def screening_figure(axis, task, directory):
    phase = task["studies"]["etapa3"]
    stages = {
        "occupancy": ["triagem", "refino", "versoes"],
        "ccpp": ["triagem", "metrica", "arvores", "kernels", "especialistas", "combinacoes"],
    }[axis]
    sign = 1 if axis == "occupancy" else -1
    points = [[sign * t["value"] for t in phase["trials"] if t["round"] == stage] for stage in stages]
    previous = "etapa2-refino2" if sign == 1 else "etapa2-refino"
    reference = -sign * task["studies"][previous]["board"][0]["selection_loss"]
    fig, ax = plt.subplots(figsize=(8.5, 4.1), layout="constrained")
    ax.boxplot(points, tick_labels=[s.capitalize() for s in stages], showfliers=False)
    positions = np.arange(1, len(stages) + 1)
    best = [max(group) if sign == 1 else min(group) for group in points]
    ax.scatter(positions, best, color="#147c73", marker="D", s=38, label="Melhor triagem por subrodada")
    ax.axhline(reference, ls="--", color="#245bac", label="Comitê histórico confirmado")
    ax.set(ylabel="F1 OOF (0,5)" if sign == 1 else "RMSE OOF (MW)",
           title="Triagem suplementar por subrodada")
    ax.legend(frameon=False, loc="best", fontsize=8)
    ax.grid(axis="y", alpha=.2)
    ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(directory / "triagem_por_subrodada.png", dpi=180)
    plt.close(fig)

def write_figures(results):
    for axis, task in results["tasks"].items():
        caption = "Occupancy" if axis == "occupancy" else "CCPP"
        metric = score_label(task["run"]) + " OOF" if axis == "occupancy" else "RMSE OOF (MW)"
        sign = 1 if axis == "occupancy" else -1
        out = REPORTS / "figuras" / axis
        if "etapa3" in task["studies"]:
            screening_figure(axis, task, out)
        if task.get("grouped_validation"):
            grouped_figure(task, out)
        trials = pd.json_normalize(task["studies"]["etapa2-base"]["trials"])
        fig, panels = plt.subplots(1, 3, figsize=(10.8, 3.6), layout="constrained")
        keys = []
        for ax, (family, param, label) in zip(panels, [
            ("knn", "neighbors", "Vizinhos"), ("rf", "depth", "Profundidade"),
            ("skmlp", "width", "Neurônios por camada"),
        ], strict=True):
            rows = trials[(trials.family == family) & (trials.state == "COMPLETE")]
            for view, group in rows.groupby("spec.view"):
                artist = ax.scatter(group["spec." + param], sign * group.value,
                                    color=COLORS[view], s=48, alpha=.78, label=view)
                keys.append((view, artist))
            ax.set(title=family, xlabel=label)
            ax.grid(axis="y", alpha=.2)
            ax.spines[["right", "top"]].set_visible(False)
        panels[0].set_ylabel("F1 OOF a 0,5" if sign == 1 else metric)
        legend = dict(keys)
        fig.legend(legend.values(), legend.keys(), ncols=len(legend), loc="outside lower center", frameon=False)
        fig.suptitle("Calibração conjunta · " + caption, x=.02, ha="left", fontweight="bold")
        fig.savefig(out / "calibracao_academica.png", dpi=180)
        plt.close(fig)

        if "stage5b" in results:
            release_figures(results, axis, out)
            continue
        board = pd.DataFrame(chosen(task)["board"])
        fig, ax = plt.subplots(figsize=(6.1, 4.2), layout="constrained")
        front = board.pareto
        colors = np.where(front, "#087f76", "#97a7bd")
        ax.scatter(board.latency_p95_ms, -sign * board.selection_loss, c=colors, s=44)
        for i, row in board.loc[front].iterrows():
            offset = 7 if i % 2 else -9
            ax.annotate(row.family, (row.latency_p95_ms, -sign * row.selection_loss),
                        xytext=(5, offset), textcoords="offset points", fontsize=9)
        ax.set(xscale="log", xlabel="p95 CPU, uma leitura (ms)", ylabel=metric,
               title="Fronteira de validação · " + caption)
        ax.margins(x=.17, y=.16)
        ax.grid(axis="both", alpha=.22)
        ax.spines[["right", "top"]].set_visible(False)
        fig.savefig(out / "tradeoff_finalistas.png", dpi=180)
        plt.close(fig)


def release_figures(results, axis, out):
    from .resultados import HOME

    task = results["tasks"][axis]
    cls = axis == "occupancy"
    selected = next(row for row in task["stage5"]["candidates"] if row["selected"])
    rows = [r for r in task["stage5"]["candidates"] if r.get("bench")]
    fig, ax = plt.subplots(figsize=(7.6, 4.6), layout="constrained")
    ax.scatter([r["bench"]["latency_p95_ms"] for r in rows], [r["score"] for r in rows],
               c="#536984", alpha=.80, s=38, label="Finalistas medidos no congelamento")
    ax.scatter(selected["bench"]["latency_p95_ms"], selected["score"],
               facecolors="none", edgecolors="#087f76", s=140, linewidth=1.5, label="Modelo selecionado")
    ax.scatter(task["deployment"]["latency_p95_ms"], selected["score"],
               c="#087f76", marker="D", s=52, label="Mesmo modelo, exportação equivalente")
    ax.axvline(1, color="#936a3e", alpha=.7, ls="--", lw=1, label="Referência de 1 ms")
    ax.set(xscale="log", xlabel="p95 em CPU, uma leitura (ms)",
           ylabel="F1 nominal · nota 80/20 (OOF)" if cls else "RMSE OOF (MW)",
           title="Qualidade e latência dos finalistas")
    ax.margins(x=.12, y=.20)
    ax.grid(alpha=.2)
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(out / "tradeoff_finalistas.png", dpi=180)
    plt.close(fig)

    history = results["stage5b"]["comparison"]
    labels = ["Original", "Etapa 3", "Etapa 4", "Etapa 5B"]
    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    palette = ("#657891", "#365d90", "#16746b", "#1a8593")
    if cls:
        for i, values in enumerate(history.values()):
            occ = values["occupancy"]
            x = np.arange(2) + (i - 1.5) * .19
            bars = ax.bar(x, [occ[k]["f1"] for k in ("official_earlier", "official_later")],
                          width=.18, label=labels[i], color=palette[i])
            ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=8)
        ax.set(xticks=range(2), xticklabels=["UCI anterior", "UCI posterior"], ylim=(0, 1.15),
               ylabel="F1 oficial", title="Occupancy · comparação nos mesmos arquivos UCI")
        ax.legend(loc="upper center", ncols=4, frameon=False, fontsize=8)
    else:
        bars = ax.bar(labels, [r["ccpp"]["ccpp"]["rmse"] for r in history.values()], color=palette, width=.62)
        ax.bar_label(bars, fmt="%.5f", padding=4)
        ax.set(ylim=(0, 4), ylabel="RMSE no holdout (MW)",
               title="CCPP · comparação na mesma partição de 1.906 linhas")
    ax.grid(axis="y", alpha=.2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "comparativo_oficial.png", dpi=180)
    plt.close(fig)

    if cls:
        sweep = pd.read_csv(HOME / "runs/etapa5a/occupancy/report/threshold_validation.csv")
        fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
        ax.plot(sweep.threshold, sweep.f1, color="#087f76", lw=2, label="F1 nominal")
        ax.plot(sweep.threshold, sweep.cost, color="#935e31", lw=1.5, ls="--", label="Custo (FP + 3FN) / n")
        ax.axvline(task["threshold"], color="#234e86", lw=1.5,
                   label=f"Limiar congelado ({task['threshold']:.5f})")
        ax.set(xlabel="Limiar", ylabel="Métrica OOF · seed 42", title="Calibração interna do ponto de operação")
        ax.legend(loc="lower center", ncols=2, frameon=False, fontsize=8)
        ax.grid(alpha=.2)
        fig.savefig(out / "threshold_validation.png", dpi=180)
        plt.close(fig)
