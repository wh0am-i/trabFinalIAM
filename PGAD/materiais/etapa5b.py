"""Evidence and academic text for the frozen Stage 5 delivery."""

from datetime import datetime
import csv
from shutil import copy2
import sqlite3

from pgad.data import HOME, partition
from pgad.etapa5 import protocol as p
from pgad.evaluate import metrics
from pgad.experiment import file_hash
from pgad.io import key, save_json

from .documentacao import table
from .resultados import num, read

ROOT = HOME / "runs"
AUDIT = HOME / "validation/etapa5b"
RELEASE = HOME / "entrega-etapa5b"
NAMES = ("academic_blocks", "official_earlier", "official_later")


def frozen_metrics(stage, task):
    return read(ROOT / stage / task / "final/metrics.json")["results"]


def published(filename, model):
    with (HOME.parent / "data/08_reporting" / filename).open() as stream:
        return next(row for row in csv.DictReader(stream) if row["model"] == model)


def group_statistics(spec):
    folds = p.records(p.locate("ccpp", spec, 42, "group"))
    return metrics("ccpp", p.flatten(folds, "target"), p.flatten(folds), .5)


def scope_table():
    rows = []
    for label in ("etapa4", "etapa5a"):
        db = ROOT / label / "queue.sqlite"
        with sqlite3.connect(db.as_uri() + "?mode=ro", uri=True) as conn:
            rows.extend(dict(stage=label, task=task, phase=phase, device=device, state=state, count=n)
                        for task, phase, device, state, n in conn.execute(
                            "SELECT task,phase,device,state,COUNT(*) FROM trials GROUP BY 1,2,3,4"))
    return rows


def audit_coverage(coverage):
    from collections import Counter
    import json

    document = HOME / "EXPLORACAO_FINAL.md"
    totals = Counter()
    observed = Counter()
    axis, reading = "", False
    for line in document.read_text().splitlines():
        if line in ("### OCCUPANCY", "### CCPP"):
            axis = line[4:].lower()
        if line == "## Resultados congelados":
            break
        if line.startswith("| Arquitetura | Visão |"):
            reading = True
        elif reading and line.startswith("| ") and not line.startswith("| ---"):
            architecture, view, generator, ratio, state, count = [cell.strip() for cell in line.strip("|").split("|")]
            observed[(axis, architecture, view, generator, float(ratio), state)] += int(count)
            totals[state] += int(count)
        elif reading and not line.startswith("|"):
            reading = False
    expected = Counter()
    db = ROOT / "etapa4/queue.sqlite"
    with sqlite3.connect(db.as_uri() + "?mode=ro", uri=True) as conn:
        for axis, recipe, state in conn.execute("SELECT task,spec,state FROM trials"):
            spec = json.loads(recipe)
            ratio = spec.get("ratio", 0)
            expected[(axis, spec["model"], spec["view"],
                      spec.get("method", "local") if ratio else "real", ratio, state)] += 1
    assert expected == observed
    assert sum(totals.values()) == 20645
    save_json(AUDIT / "cobertura-conferida.json", dict(matrix_counts=totals, queue=coverage))


def confirmed_rows(data, task):
    winner = data["winners"][task]
    confirmed = []
    rows = sorted(data["details"][task]["rows"], key=lambda r: -r["decision"])
    for row in rows:
        if not row["complete"]:
            continue
        cls = task == "occupancy"
        spec = row["spec"]
        confirmed.append(dict(id=row["id"], selected=row["id"] == winner["id"],
                              name=spec.get("family", spec["model"]), view=spec["view"],
                              origin=row["origin"], score=row["decision"] if cls else -row["decision"],
                              primary=row["score_mean"] if cls else -row["score_mean"],
                              alternate=row["alternate"]["score"] if cls else -row["alternate"]["score"],
                              threshold=row["cut"] if cls else None, sd=row["seed_sd"], bench=row.get("benchmark")))
    return confirmed


def enrich(results):
    all_candidates = read(ROOT / "etapa5a/finalistas.json")
    c = results["tasks"]["ccpp"]
    logit = published("eixo_a_metrics.csv", "LogisticRegression")
    mlp = published("eixo_a_metrics.csv", "MLP")
    rf = published("eixo_b_metrics.csv", "RandomForest")
    published_final = {"occupancy": {}, "ccpp": {"ccpp": dict(rmse=float(rf["test_rmse_mw"]),
                        mae=float(rf["test_mae_mw"]), r2=float(rf["test_r2"]))}}
    for part, col in zip(NAMES[1:], ("oot1_f1", "oot2_f1"), strict=True):
        published_final["occupancy"][part] = dict(f1=float(logit[col]))

    data = dict(
        sealed_at=results["decision"]["sealed_at"],
        evaluated_at={task: datetime.fromtimestamp(
            (ROOT / "etapa5a" / task / "final/metrics.json").stat().st_mtime, p.TZ).isoformat()
            for task in ("occupancy", "ccpp")},
        queue=all_candidates["queue"],
        reused={"occupancy": 7090, "ccpp": 6910},
        recovered_cuda={"occupancy": 84, "ccpp": 34},
        oof_ensembles={"occupancy": 1380, "ccpp": 1950},
        coverage=scope_table(),
        comparison={},
        exports={},
        incumbent_audit=all_candidates["details"]["occupancy"]["audit"],
        published_mlp={part: float(mlp[col]) for part, col in zip(NAMES, ("test_f1", "oot1_f1", "oot2_f1"), strict=True)},
        published_cv=dict(logistic_f1=float(logit["cv_f1"]), mlp_f1=float(mlp["cv_f1"]), rf_rmse=float(rf["cv_rmse_mw"])),
    )
    audit_coverage(data["coverage"])
    data["comparison"]["Original"] = published_final
    for stage in ("etapa3", "etapa4", "etapa5a"):
        data["comparison"][stage] = {task: frozen_metrics(stage, task) for task in ("occupancy", "ccpp")}

    group = {c["winner"]: group_statistics(all_candidates["winners"]["ccpp"]["spec"])}
    for stage in ("etapa3", "etapa4"):
        old = read(ROOT / stage / "ccpp/validation_robustness.json")["results"]
        family = read(ROOT / stage / "ccpp/frozen.json")["family"]
        group[family] = old[family]
    c["grouped_validation"] = dict(method="GroupKFold de cinco folds agrupados pelo valor de V",
                                  distinct_levels=int(partition("ccpp").V.nunique()), seeds=[42], results=group)
    for task, item in results["tasks"].items():
        selected = all_candidates["winners"][task]
        selection = results["decision"]["tasks"][task]
        src = ROOT / item["run"] / task
        frozen = selection["frozen"]
        assert file_hash(src / "models" / (item["winner"] + ".pkl")) == frozen["model_sha256"]
        assert file_hash(src / "confirmation" / (item["winner"] + ".json")) == selection["recipe_sha256"]
        assert key(read(src / "manifest.json")) == frozen["manifest"]
        assert read(src / "final/metrics.json")["frozen"] == frozen
        assert data["sealed_at"] < data["evaluated_at"][task]
        item["stage5"] = dict(candidates=confirmed_rows(all_candidates, task), selected=selected)
        export = read(AUDIT / f"exportacao-{task}.json")
        artifact = RELEASE / "modelos" / f"{task}-exportacao-equivalente.pkl"
        assert export["parent_sha256"] == frozen["model_sha256"]
        assert export["export_sha256"] == file_hash(artifact)
        repeated = read(AUDIT / "bench-replicado.json")[task]
        output = median_run(export["benchmark_runs"])
        item["deployment_frozen"] = median_run(repeated)
        item["deployment"] = output
        data["exports"][task] = dict(export, benchmark=output, frozen_runs=repeated)

    occ = results["tasks"]["occupancy"]["stage5"]["selected"]
    data["occupancy_branches"] = []
    for member in occ["spec"]["members"]:
        folder = p.locate("occupancy", member)
        summary = p.summary("occupancy", p.records(folder))
        data["occupancy_branches"].append(summary)
    synthetic = occ["spec"]["members"][0]
    data["occupancy_paired"] = []
    for ratio in (0, .1):
        member = dict(synthetic, ratio=ratio)
        folder = p.locate("occupancy", member)
        if folder:
            data["occupancy_paired"].append(dict(ratio=ratio, **p.summary("occupancy", p.records(folder))))
    data["timeline"] = timeline(results, data, logit, rf)
    return data


def median_run(runs):
    return sorted(runs, key=lambda r: r["latency_p95_ms"])[len(runs) // 2]


def timeline(results, data, logit, rf):
    a, b = (results["tasks"][k] for k in ("occupancy", "ccpp"))
    get = lambda item, stage, sign: sign * item["studies"][stage]["board"][0]["selection_loss"]
    rows = [
        ["Original · logística / Random Forest", float(logit["cv_f1"]), "CV histórica por linha",
         float(rf["cv_rmse_mw"]), "Original"],
        ["Etapa 1 · infraestrutura e smokes", None, "Sem ranking comparável", None, None],
        ["Etapa 2 · base", get(a, "etapa2-base", -1), "F1 OOF a 0,5 · duas seeds",
         get(b, "etapa2-base", 1), None],
        ["Etapa 2 · refino", get(a, "etapa2-refino", -1), "F1 OOF a 0,5 · três seeds",
         get(b, "etapa2-refino", 1), None],
        ["Etapa 2 · segundo refino", get(a, "etapa2-refino2", -1), "F1 OOF a 0,5 · três seeds", None, None],
        ["Etapa 3", get(a, "etapa3", -1), "F1 OOF a 0,5", get(b, "etapa3", 1), "etapa3"],
        ["Etapa 4", -a["studies"]["etapa4"]["board"][0]["selection_loss"], "F1 ponderado por cenários¹",
         next(r["selection_loss"] for r in b["studies"]["etapa4"]["board"] if r["family"] == "mix-05"), "etapa4"],
        ["Etapa 5A · seleção", a["stage5"]["selected"]["decision"], "F1 nominal · nota 80/20",
         -b["stage5"]["selected"]["decision"], None],
        ["Etapa 5B · avaliação", a["stage5"]["selected"]["decision"], "Validação congelada em 5A",
         -b["stage5"]["selected"]["decision"], "etapa5a"],
    ]
    rows[6][1] = data["incumbent_audit"]["archived_decision_score"]
    keys = ["Etapa / modelo", "F1 de validação", "Protocolo Occupancy", "RMSE OOF (MW)",
            "F1 blocos reservados", "F1 UCI anterior", "F1 UCI posterior", "RMSE holdout (MW)"]
    values = []
    for label, f1, protocol, rmse, stage in rows:
        evaluated = data["comparison"].get(stage, {})
        occ = evaluated.get("occupancy", {})
        power = evaluated.get("ccpp", {}).get("ccpp", {})
        values.append(dict(zip(keys, [label, f1, protocol, rmse, *(occ.get(part, {}).get("f1") for part in NAMES),
                                      power.get("rmse")], strict=True)))
    return values


def validation_summary(results):
    data = results["stage5b"]
    a, b = (results["tasks"][k] for k in ("occupancy", "ccpp"))
    wa, wb = (item["stage5"]["selected"] for item in (a, b))
    f = data["comparison"]
    score = lambda row, k: num(row[k], 5)
    gap_a = [f["etapa5a"]["occupancy"][name]["f1"] - f["Original"]["occupancy"][name]["f1"] for name in NAMES[1:]]
    original_b = f["Original"]["ccpp"]["ccpp"]["rmse"]
    now_b = b["final"]["ccpp"]["rmse"]
    improve_b = 100 * (1 - now_b / original_b)
    more_b = now_b - f["etapa4"]["ccpp"]["ccpp"]["rmse"]
    return [
        f"O congelamento ocorreu em **{data['sealed_at'][11:19]} BRT**. As métricas oficiais foram gravadas às "
        f"{data['evaluated_at']['occupancy'][11:19]} (Occupancy) e {data['evaluated_at']['ccpp'][11:19]} (CCPP).",
        "",
        f"- **Occupancy** · média OOF principal **{score(wa, 'score_mean')}**, quatro cortes adicionais "
        f"**{score(wa['alternate'], 'score')}**, nota **{score(wa, 'decision')}** e limiar congelado "
        f"**{num(a['threshold'], 8)}**. Diferença frente à logística original de "
        f"**{num(100 * gap_a[0], 2)}** e **{num(100 * gap_a[1], 2)} p.p. de F1** nos arquivos UCI.",
        f"- **CCPP** · validação **{num(-wb['decision'], 5)} MW** e holdout **{num(now_b, 5)} MW**. "
        f"Redução de **{num(improve_b, 2)}%** frente ao Random Forest original. O holdout da Etapa 4 "
        f"obteve RMSE **{num(more_b, 5)} MW menor**. A decisão permaneceu congelada.",
        "",
    ]


def write_comparison(results):
    data = results["stage5b"]
    lines = ["# Comparativo e metodologia · Etapa 5B", "", *validation_summary(results)]
    lines += ["## Histórico de métricas", "",
              "As quatro colunas finais registram partições de avaliação. OOF designa previsões de desenvolvimento.",
              ""]
    timeline = data["timeline"]
    lines += table(list(timeline[0]), [[num(v, 5) if isinstance(v, float) else "—" if v is None else v
                                      for v in r.values()] for r in timeline])
    lines += [
        "¹ Etapa 4 usou 50% nominal e 50% de cenários simulados no Occupancy. As métricas de CV em Occupancy "
        "mudam entre as etapas. A logística original tem CV 0,97429 e F1 0,96919 no holdout estratificado por "
        "linha. A MLP original tem CV 0,98383 e F1 0,98571 no holdout por linha, 0,92331 e 0,92151 nos UCI. "
        "O holdout original por linha tem composição diferente dos blocos PGAD. O RMSE de holdout do CCPP "
        "usa a mesma divisão original após deduplicação. Na Etapa 2, o XGBoost de Occupancy com Mixup +10% "
        "caiu de 0,99140 em duas seeds para 0,97997 em três.",
        "",
        "## Seleção, reuso e exposição histórica", "",
        "Occupancy tem cinco folds de treino anterior à validação, com embargo de 30 registros. "
        "O ajuste de limiar exclui o fold avaliado. O controle prequencial usa apenas os folds precedentes. "
        "A nota confirma 80% da média nas três seeds e 20% em quatro cortes adicionais, com embargo de 45 "
        "registros. O limiar operacional usa as previsões OOF completas da seed 42. No CCPP, cinco folds "
        "embaralhados medem RMSE e cinco grupos de vácuo disjuntos medem extrapolação. Uma faixa predefinida "
        "de 0,001 MW tratou pequenas diferenças de RMSE como equivalentes para desempate por p95. "
        "O vencedor fez 2,618753 MW, frente ao mínimo de 2,618288 MW, e 4,579334 MW nos grupos disjuntos, "
        "frente a 4,583403 MW desse rival. Os p95 de seleção foram 0,956 e 1,063 ms, respectivamente.",
        "",
        "O CatBoost da Etapa 4 teve F1 0,990736 na seed 42 no corte arquivado de 0,10, F1 cruzado 0,893548 "
        "na mesma seed com recalibração nominal e nota de confirmação 0,933175. O blend da Etapa 3 fez "
        "0,989420 na confirmação equivalente. Em CCPP, Etapas 3, 4 e 5A fizeram 2,690015, 2,628284 "
        "e 2,618753 MW nos folds principais. A Etapa 4 preserva seu menor RMSE histórico de holdout. "
        "As referências reajustadas e seus hiperparâmetros têm procedência histórica.",
        "",
        "Os dois arquivos UCI de Occupancy e o holdout CCPP já haviam sido consultados no projeto original "
        "e nas Etapas 3 e 4. O projeto original também viu minutos hoje reservados no holdout PGAD por "
        "blocos. A Etapa 5A usou apenas o desenvolvimento. A 5B abriu as partições congeladas para produzir "
        "o resultado da configuração já escolhida e aferir paridade da tradução algébrica. As exposições "
        "históricas limitam a independência como evidência confirmatória. A validação de hiperparâmetros "
        "reutiliza folds, e seeds não são repetições independentes de coleta.",
        "",
        "## Cobertura efetiva", "",
        "A Etapa 4 registrou 14.099 conclusões, incluindo 2.660 misturas calculadas em OOF, 5.496 podas, "
        "1.044 adiadas e seis falhas de tempo por trial. Os 1.044 adiamentos pertenciam à fila CUDA da "
        "fase C no fim do orçamento. A Etapa 5A concluiu 118 desses registros, 84 em Occupancy e 34 em CCPP. "
        "Nenhuma receita CUDA recuperada substituiu as finalistas congeladas.",
        "",
        "Na 5A, 13.217 conclusões foram da triagem A, 28 da fila de misturas D e 69 da confirmação F. "
        "Foram 205 conclusões CUDA, 768 adiamentos CPU e uma falha por limite individual. Foram reindexadas "
        "14.000 receitas primárias completas da Etapa 4 e calculadas 1.380 misturas OOF de Occupancy "
        "e 1.950 de CCPP. Contagens de fila, rankings deduplicados e combinações avaliadas são unidades diferentes.",
        "",
        "## Latência da exportação equivalente", "",
    ]
    bench_rows = []
    for task, label in (("occupancy", "Occupancy"), ("ccpp", "CCPP")):
        e = data["exports"][task]
        for stage, readings in (("Bundle congelado", e["frozen_runs"]), ("Exportação equivalente", e["benchmark_runs"])):
            record = median_run(readings)
            bench_rows.append([label, stage, num(record["latency_p50_ms"]), num(record["latency_p95_ms"]),
                               num(record["latency_p99_ms"]), num(record["throughput_rows_s"], 0),
                               ", ".join(num(r["latency_p95_ms"]) for r in readings),
                               num(record["model_bytes"] / 1024, 1)])
    lines += table(["Eixo", "Execução", "p50 (ms)", "p95 (ms)", "p99 (ms)", "Linhas/s", "Três p95 (ms)", "KiB"], bench_rows)
    lines += [
        "Cada repetição é um processo novo com uma thread no Xeon E5-2697 v3, 512 leituras individuais "
        "após aquecimento, incluindo o pré-processamento e, em Occupancy, a janela causal. A linha usa a "
        "medição mediana por p95. Os lotes têm até 256 leituras. O benchmark do notebook reproduz a tabela "
        "dos registros medidos. Aquisição física, rede e acionamento ficam fora do intervalo medido.",
        "",
        "As splines do Occupancy foram combinadas com os coeficientes da logística, convertidas para "
        "polinômios por trecho e avaliadas por Horner. O código compartilha a leitura dos sensores e "
        "calcula somente os atributos temporais efetivamente usados. No CCPP, cada tendência cúbica "
        "já estava fundida com seus coeficientes ridge. A exportação avalia essas curvas por Horner "
        "e preserva o pré-processamento compartilhado e as mesmas correções locais. A remoção do ramo "
        "XGBoost de peso zero foi validada para o CatBoost da Etapa 4. O Occupancy desta entrega usa "
        "dois membros de peso positivo.",
        "",
        f"Erro absoluto máximo nas verificações da exportação em Occupancy "
        f"{max(data['exports']['occupancy']['max_error'].values()):.2e} em probabilidade, com zero "
        f"classes alteradas. Em CCPP, {max(data['exports']['ccpp']['max_error'].values()):.2e} MW. "
        "A avaliação oficial reporta os bundles selecionados, com saídas equivalentes nas partições auditadas.",
        "",
        "Receitas completas e hashes em `../modelos/decisao-validacao.json`, "
        "`../modelos/receitas-e-exportacoes.json` e no registro de validação desta entrega.",
    ]
    path = RELEASE / "reports/COMPARATIVO.md"
    path.write_text("\n".join(lines) + "\n")
    (RELEASE / "modelos/decisao-validacao.json").write_bytes((ROOT / "etapa5a/decisao-validacao.json").read_bytes())
    for task, item in results["tasks"].items():
        source = ROOT / item["run"] / task
        for original, name in (
            (source / "models" / (item["winner"] + ".pkl"), "bundle-congelado.pkl"),
            (source / "manifest.json", "manifesto.json"),
            (source / "confirmation" / (item["winner"] + ".json"), "confirmacao.json"),
        ):
            copy2(original, RELEASE / "modelos" / f"{task}-{name}")
    save_json(RELEASE / "modelos/receitas-e-exportacoes.json", {
        task: dict(recipe=item["stage5"]["selected"]["spec"], export=data["exports"][task])
        for task, item in results["tasks"].items()
    })
    return path


def write_guide(results):
    lines = ["# Guia de estudo e arguição · PGAD", "",
             "Matheus Covre de Queiroz e Pedro Dias Sartorio", "",
             "## Números que a dupla deve saber", "", *validation_summary(results)]
    a, b = (results["tasks"][k] for k in ("occupancy", "ccpp"))
    lines += table(["Partição de Occupancy", "F1", "Precision", "Recall", "AUC ROC", "FP", "FN"],
                   [[label, *(num(r[k], 5) for k in ("f1", "precision", "recall", "roc_auc")), r["fp"], r["fn"]]
                    for label, r in zip(["Blocos reservados", "UCI anterior", "UCI posterior"],
                                        (a["final"][k] for k in NAMES), strict=True)])
    power = b["final"]["ccpp"]
    lines += [
        f"No CCPP, MAE **{num(power['mae'], 5)} MW**, R² **{num(power['r2'], 5)}**, viés residual "
        f"**{num(power['bias'], 5)} MW** e p95 do erro absoluto **{num(power['abs_error_p95'], 5)} MW**.",
        "",
        f"Latências medianas da exportação equivalente **{num(a['deployment']['latency_p95_ms'])} ms** "
        f"em Occupancy e **{num(b['deployment']['latency_p95_ms'])} ms** em CCPP. Cada execução mede "
        "512 leituras com pré-processamento. Consulte as três repetições e a tabela de todas as etapas "
        "no [comparativo](reports/COMPARATIVO.md).",
        "",
    ]
    path = RELEASE / "GUIA_DE_ESTUDO.md"
    path.write_text("\n".join(lines) + "\n" + (HOME / "materiais/guia_etapa5b.md").read_text())
    return path
