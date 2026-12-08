"""Create an offline dashboard for the measured PGAD experiments."""

import base64
from html import escape
import json

import pandas as pd

from .resultados import HOME, PARTITIONS, REPORTS, chosen


def image_url(path):
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def write_dashboard(results):
    bundle = {"tasks": {}, "parts": PARTITIONS}
    release = results.get("stage5b")
    final = results.get("stage6")
    if release:
        bundle["timeline"] = release["timeline"]
        bundle["sealedAt"] = release["sealed_at"]
    for axis, item in results["tasks"].items():
        directory = REPORTS / "figuras" / axis
        chart = {p.stem: image_url(p) for p in directory.glob("*.png")}
        phases = {}
        for scope, phase in item["studies"].items():
            report = HOME / "runs" / scope / axis / "report"
            families = {}
            for row in phase["board"]:
                family = row["family"]
                conf = phase["confirmation"][family]
                variants = []
                for name, v in conf["variants"].items():
                    spec = v["spec"]
                    variants.append(dict(name=name, score=v["score_mean"], sd=v["score_std"],
                                         selected=conf["selected"] == name, spec=spec,
                                         conditions=v["seeds"][0]["metrics"]))
                families[family] = dict(row=row, variants=variants)
            charts = {} if scope in {"etapa5a","etapa6"} else {
                k: image_url(report / (k + ".png"))
                for k in ("optuna_validation", "pareto_projection")
            }
            phases[scope] = dict(families=families, trials=phase["trials"], charts=charts)
        report = HOME / "runs" / item["run"] / axis / "report"
        if final and not (report/"development_statistics.csv").exists():
            report = HOME / "runs/etapa5a" / axis / "report"
        stats = pd.read_csv(report / "development_statistics.csv", index_col=0).T
        bundle["tasks"][axis] = dict(
            winner=item["winner"], run=item["run"], final=item["final"],
            baseline=item["baseline"], legacy=item["legacy"], benchmark=item["deployment"],
            grouped=item.get("grouped_validation"),
            threshold=item["threshold"], phases=phases, charts=chart, folds=chosen(item)["manifest"]["folds"],
            stats=stats.to_dict(orient="index"),
        )
        if release:
            bundle["tasks"][axis].update(
                stage5=dict(finalists=item["stage5"]["candidates"], reused=release["reused"][axis],
                            combinations=release["oof_ensembles"][axis]),
                comparison={stage: item[axis] for stage, item in release["comparison"].items()},
                export_p95=[r["latency_p95_ms"] for r in release["exports"][axis]["benchmark_runs"]],
            )
        if final:
            winner=final["winners"][axis]
            data=bundle["tasks"][axis]
            phases.setdefault("etapa6",phases[item["run"]])
            data.update(run="etapa6",stage6=dict(
                selected={"id":winner["id"],"policy":winner["policy"]},ranked=final["ranked"][axis],
                completed=final["by_axis"].get(axis,0),retained=bool(winner.get("retained")),
                rows=[dict(id=r["id"],family=r["spec"]["model"],policy=r["policy"],
                           score=r["decision"],primary=r["primary"],alternate=r["alternate"],
                           sd=r["seed_sd"],p95=r.get("benchmark",{}).get("latency_p95_ms"))
                      for r in final["finalists"][axis]]))
            data["comparison"]["etapa6"]=final["official"][axis]
            data["export_p95"]=[r["latency_p95_ms"] for r in winner.get("runs",release["exports"][axis]["benchmark_runs"])]
    if final:
        bundle["timeline"]=final["timeline"]
        bundle["sealedAt"]=final["decision"]["sealed_at"]
    contents = (HOME / "materiais/dashboard.html").read_text()
    contents = contents.replace("<!--RESULTS-->", json.dumps(bundle, ensure_ascii=False).replace("</", "<\\/"))
    contents = contents.replace("<!--DECISION-->", escape(results["decision"]["rationale"]))
    path = REPORTS / "dashboard.html"
    path.write_text(contents)
    return path
