"""Build figures solely from development data, stored OOF predictions and final exports."""

import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from .data import COLS, HOME, TARGET
from .evaluate import metrics
from .io import key


def report(run, task, frame, cfg):
    os.environ.setdefault("MPLCONFIGDIR", str(HOME / ".mpl"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dest = run / "report"
    dest.mkdir(exist_ok=True)

    def finish(fig, name):
        fig.tight_layout()
        fig.savefig(dest / (name + ".png"), dpi=130)
        plt.close(fig)

    cols = COLS[task] + [TARGET[task]]
    frame[cols].describe().to_csv(dest / "development_statistics.csv")
    corr = frame[cols].corr()
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(cols)), cols, rotation=30, ha="right")
    ax.set_yticks(range(len(cols)), cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center")
    fig.colorbar(im, ax=ax)
    finish(fig, "pearson_development")
    fig, ax = plt.subplots()
    x, y = ("Light", "CO2") if task == "occupancy" else ("AT", "PE")
    ax.scatter(frame[x], frame[y], s=3, c=frame[TARGET[task]], alpha=0.4)
    ax.set(xlabel=x, ylabel=y)
    finish(fig, "sensor_scatter_development")
    board = pd.read_json(run / "leaderboard.json")
    board.to_csv(dest / "validation_models.csv", index=False)
    fig, ax = plt.subplots()
    for row in board.itertuples():
        ax.scatter(
            row.latency_p95_ms, -row.selection_loss, marker="*" if row.pareto else "o"
        )
        ax.annotate(row.family, (row.latency_p95_ms, -row.selection_loss), fontsize=7)
    ax.set(
        xscale="log",
        xlabel="p95 CPU batch=1 (ms)",
        ylabel="F1 (0.5)" if task == "occupancy" else "−RMSE (MW)",
    )
    finish(fig, "pareto_projection")
    import optuna

    fig, ax = plt.subplots()
    trials = []
    for family in board.family:
        study = optuna.load_study(
            study_name=family, storage=f"sqlite:///{(run / 'optuna.db').resolve()}"
        )
        data = study.trials_dataframe()
        data["family"] = family
        trials.append(data)
        good = data[data.state == "COMPLETE"]
        ax.plot(good.number, good.value, marker=".", label=family)
    pd.concat(trials).to_csv(dest / "trials.csv", index=False)
    ax.set(xlabel="Trial", ylabel="F1 ou −RMSE de validação")
    ax.legend(fontsize=6, ncols=2)
    finish(fig, "optuna_validation")
    frozen = json.loads((run / "frozen.json").read_text())
    cut = frozen["threshold"]
    winner = frozen["family"]
    conf = json.loads((run / "confirmation" / (winner + ".json")).read_text())
    outcome = conf["variants"][conf["selected"]]
    fold_dir = run / "folds" / key(dict(spec=outcome["spec"], seed=cfg["seeds"][0]))
    entries = []
    for path in sorted(fold_dir.glob("fold-*.npz")):
        with np.load(path) as f:
            entries.append(
                pd.DataFrame(
                    dict(
                        row=frame.index[f["position"]],
                        target=f["target"],
                        prediction=f["prediction"],
                        fold=f["fold"],
                    )
                )
            )
    oof = pd.concat(entries)
    oof.to_csv(dest / "winner_validation.csv", index=False)
    sources = {"validation": oof}
    final = run / "final"
    if (final / "metrics.json").exists():
        sources.update({p.stem: pd.read_csv(p) for p in final.glob("*.csv")})
    for subset, values in sources.items():
        y, p = values.target.to_numpy(), values.prediction.to_numpy()
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        if task == "occupancy":
            fpr, tpr, _ = roc_curve(y, p)
            axes[0].plot(fpr, tpr)
            axes[0].set(xlabel="Taxa de falsos positivos", ylabel="Sensibilidade")
            cm = np.array(metrics(task, y, p, cut)["confusion_normalized"])
            axes[1].imshow(cm, vmin=0, vmax=1, cmap="Blues")
            for i, j in np.ndindex(2, 2):
                axes[1].text(j, i, f"{cm[i, j]:.3f}", ha="center")
            axes[1].set(xlabel="Previsto", ylabel="Real", xticks=[0, 1], yticks=[0, 1])
        else:
            axes[0].scatter(y, p, s=3, alpha=0.4)
            axes[0].plot([y.min(), y.max()], [y.min(), y.max()], color="black")
            axes[0].set(xlabel="Real (MW)", ylabel="Previsto (MW)")
            axes[1].scatter(p, y - p, s=3, alpha=0.4)
            axes[1].axhline(0, color="black")
            axes[1].set(xlabel="Previsto (MW)", ylabel="Resíduo (MW)")
            r = pd.DataFrame(dict(predicted=p, residual=y - p))
            r.groupby(pd.qcut(p, 10, duplicates="drop"), observed=True).residual.agg(
                ["size", "mean", "std"]
            ).to_csv(dest / (subset + "_residual_bins.csv"))
        finish(fig, subset + "_diagnostic")
    if task == "occupancy":
        grid = np.unique(np.r_[np.linspace(0, 1, 101), cut])
        records = []
        for t in grid:
            out = metrics(
                task,
                oof.target.to_numpy(),
                oof.prediction.to_numpy(),
                t,
                cfg["fp_cost"],
                cfg["fn_cost"],
            )
            records.append(dict(threshold=t, cost=out["cost_per_row"], f1=out["f1"]))
        sweep = pd.DataFrame(records)
        sweep.to_csv(dest / "threshold_validation.csv", index=False)
        ax = sweep.plot(x="threshold", y=["cost", "f1"])
        ax.axvline(cut, color="black", ls="--")
        finish(ax.figure, "threshold_validation")
