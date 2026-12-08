"""Render the numeric experimental record from the same data as the other materials."""

from collections import Counter

from .resultados import PARTITIONS, REPORTS, approved, chosen, num, pgad_ablation, score_label


def table(headers, rows):
    return ["| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
            *["| " + " | ".join(map(str, row)) + " |" for row in rows], ""]


def recipe(spec):
    source = f"{spec['method']} +{spec['ratio'] * 100:g}%" if spec["ratio"] else "real"
    return f"{spec['view']} · {source}"


def write_results(results):
    tasks = results["tasks"]
    lines = [
        "# Resultados medidos do PGAD", "",
        "Matheus Covre de Queiroz e Pedro Dias Sartorio · Desafio Final IAM", "",
        "## Decisão registrada antes dos testes", "",
        results["decision"]["rationale"], "",
    ]
    for axis, item in tasks.items():
        phase = chosen(item)
        saved = results["decision"]["tasks"][axis]["frozen"]
        spec = approved(item)["spec"]
        description = recipe(spec)
        if item["run"] == "etapa5a" and "members" in spec:
            description = " + ".join(f"{100 * w:g}% {m['model']} ({recipe(m)})"
                                      for w, m in zip(spec["weights"], spec["members"], strict=True))
        lines += [
            f"- **{axis.upper()}** · `{item['run']}` / `{item['winner']}` ({description}). "
            f"Bundle SHA-256 `{saved['model_sha256']}`."
        ]
    if results.get("stage5b"):
        from .etapa5b import validation_summary
        lines += ["", *validation_summary(results),
                  "A tabela histórica, a auditoria de cobertura e os benchmarks replicados estão em [Comparativo e metodologia](COMPARATIVO.md).",
                  ""]
    lines += ["", "## Treinamento e consumo de VRAM", "", results["gpu_kernel"], ""]
    lines += table(["Execução", "Minutos", "Pico amostrado processo (MiB)", "Pico amostrado placa (MiB)"],
                   [[name, num(r["wall_seconds"] / 60, 2), r["peak_pipeline_mib_sampled"],
                     r["peak_device_mib_sampled"]] for name, r in results["gpu"].items()
                    if r["exit_code"] == 0])
    lines += ["A amostra de VRAM tem intervalo de 2 s. O valor da placa inclui interface gráfica e outros processos. "
              "A busca ampla usou FP32, um processo CUDA por vez e zero workers de DataLoader. "
              "Na Etapa 3, a RTX também ajustou 24 receitas de kernel ridge denso. As três seeds da referência "
              "CfC de CCPP rodaram em processos CUDA concorrentes, com cerca de 164 s até a última seed. "
              "A consolidação reutilizou esses folds. Árvores, especialistas locais e inferência usaram CPU.", ""]
    for axis, item in tasks.items():
        cls = axis == "occupancy"
        sign = 1 if cls else -1
        primary_name = "F1 (0,5)" if cls else "RMSE (MW)"
        name = "Occupancy" if cls else "CCPP"
        lines += [f"## {name}", "", "### Rodadas e candidatos", ""]
        for scope, phase in item["studies"].items():
            if scope == "etapa5a" and item.get("stage5"):
                rows = item["stage5"]["candidates"]
                lines += ["**Etapa 5A** · finalistas com três seeds e confirmação no protocolo adicional. "
                          "Os p95 abaixo correspondem aos bundles medidos na seleção.", ""]
                lines += table(["ID", "Família", "Visão", "F1 principal" if cls else "RMSE principal (MW)",
                                "F1 adicional" if cls else "RMSE agrupado (MW)",
                                "F1 nominal · nota 80/20" if cls else "RMSE de seleção (MW)", "p95 (ms)", "Escolhido"],
                               [[r["id"], r["name"], r["view"], num(r["primary"], 6), num(r["alternate"], 6),
                                 num(r["score"], 6), num(r["bench"]["latency_p95_ms"]) if r["bench"] else "—",
                                 "sim" if r["selected"] else ""] for r in rows])
                continue
            states = Counter(t["state"] for t in phase["trials"])
            manifest = phase["manifest"]
            cfg = manifest["config"]
            lines += [f"**{scope}** · {len(phase['board'])} famílias · "
                      f"{states['COMPLETE']} trials completos e {states['PRUNED']} podados · "
                      f"{cfg['folds']} folds · seeds {', '.join(map(str,cfg['seeds']))}.", ""]
            rows = []
            for row in phase["board"][:8]:
                c = phase["confirmation"][row["family"]]
                s = c["variants"][c["selected"]]["spec"]
                rows.append([row["family"], recipe(s), num(-sign * row["selection_loss"], 5),
                             num(row["seed_sd"], 5), num(row["latency_p95_ms"]),
                             num(row["model_bytes"]/1024, 1), "sim" if row["pareto"] else ""])
            header = score_label(scope) if cls else primary_name
            lines += table(["Família", "Dados", header, "DP", "p95 (ms)", "Bundle (KiB)", "Pareto"], rows)

        phase = chosen(item)
        best = approved(item)
        lines += ["### Ablações", "",
                  "Um valor maior de F1 ou menor de RMSE favorece a variante. As comparações usam os mesmos folds e seeds.", ""]
        ablation_run, pgad = pgad_ablation(item)
        lines += [f"Ablação de destilação em `{ablation_run}`.", ""]
        lines += table(["Variante PGAD", primary_name, "DP"], [
            [label, num(sign * pgad[variant]["score_mean"],5), num(pgad[variant]["score_std"],5)]
            for variant, label in [
                ("search_winner", "Aluno proposto"), ("student_only", "Aluno supervisionado"),
                ("no_physics_loss", "Aluno sem perda física"), ("teacher_only", "Comitê no treino completo"),
            ]
        ])
        rows = []
        synthetic = item["studies"]["etapa2-refino"]["confirmation"]
        for family, state in synthetic.items():
            variants = state["variants"]
            if "no_synthesis" in variants:
                fitted = variants["search_winner"]
                matched = variants["no_synthesis"]
                rows.append([family, recipe(fitted["spec"]), num(sign * fitted["score_mean"], 5),
                             num(sign * matched["score_mean"], 5), state["selected"]])
        if rows:
            lines += ["Controles de síntese observados no primeiro refinamento.", ""]
            lines += table(["Família", "Receita sintética", primary_name, "Controle pareado", "Variante escolhida"], rows)
        lines += ["O comitê da ablação aprende no treino inteiro de cada fold. O professor que gera alvos suaves "
                  "aprende em uma partição interna menor e prediz linhas reais que ficaram de fora dela.", ""]

        if "etapa3" in item["studies"]:
            third = item["studies"]["etapa3"]
            stages = {}
            for trial in third["trials"]:
                if trial["round"] and trial["value"] is not None:
                    stages.setdefault(trial["round"], []).append(trial["value"])
            lines += ["### Triagens adicionais", "",
                      "F1 a 0,5 ou RMSE nas propostas da seed inicial. "
                      "A confirmação reexecuta as finalistas em três seeds. "
                      "Controles reutilizados aparecem com a mesma partição, receita e seed.", ""]
            lines += table(["Subrodada", "Receitas registradas", primary_name],
                           [[stage, len(values), num(sign * max(values), 6)] for stage, values in stages.items()])
        grouped = item.get("grouped_validation")
        if grouped:
            lines += ["### Níveis de vácuo fora do treino", "",
                      f"{grouped['method']} em {grouped['distinct_levels']} níveis. "
                      "Esse diagnóstico usa o desenvolvimento e mede transferência entre níveis observados em grupos disjuntos.", ""]
            lines += table(["Modelo", "RMSE (MW)", "MAE (MW)", "R²"],
                           [[label, num(v["rmse"], 5), num(v["mae"], 5), num(v["r2"], 5)]
                            for label, v in grouped["results"].items()])
        lines += ["### Avaliação congelada", ""]
        baseline = item["baseline"]
        rows = []
        if cls:
            lines += [f"Limiar OOF do congelado **{num(item['threshold'],6)}**. Limiar OOF da MLP de referência "
                      f"**{num(baseline['threshold'],6)}**. Custo por linha calculado com FP × 1 e FN × 3.", ""]
            if item.get("stage5"):
                lines += ["Na Etapa 5A, o limiar maximiza F1 nominal OOF. O custo relativo é uma medida de engenharia.",
                          ""]
            metrics = ["f1", "precision", "recall", "roc_auc", "pr_auc", "fp", "fn", "cost_per_row"]
            headers = ["F1", "Precision", "Recall", "AUC ROC", "AUC PR", "FP", "FN", "Custo/linha"]
        else:
            metrics = ["rmse", "mae", "r2", "bias", "abs_error_p95"]
            headers = ["RMSE (MW)", "MAE (MW)", "R²", "Viés (MW)", "p95 abs. erro (MW)"]
        for part, values in item["final"].items():
            for label, m in [(item["winner"], values), (baseline["name"] + " original", baseline["results"][part])]:
                rows.append([PARTITIONS[part], label,
                             *[m[k] if k in ("fp", "fn") else num(m[k], 5) for k in metrics]])
        lines += table(["Partição", "Modelo", *headers], rows)
        if cls:
            later = item["final"]["official_later"]
            older = baseline["results"]["official_later"]
            lines += [
                f"No período oficial posterior, o congelado obteve recall de {num(100 * later['recall'], 2)}%, "
                f"com {later['fn']} falsos negativos e AUC ROC de {num(later['roc_auc'], 4)}. "
                f"O F1 foi {num(later['f1'], 4)} frente a {num(older['f1'], 4)} da MLP reajustada. "
                "A recomendação para controle deve considerar o desempenho do limiar em dias representativos da instalação.",
                "",
            ]

        lines += ["### Perfil de inferência", ""]
        profiles = [(item["winner"], item["deployment"]), (baseline["name"] + " reajustado", baseline["benchmark"])]
        if item.get("stage5"):
            profiles[0] = (item["winner"] + " · exportação equivalente", item["deployment"])
            profiles.insert(1, (item["winner"] + " · bundle congelado", item["deployment_frozen"]))
        lines += table(["Modelo", "p50 (ms)", "p95 (ms)", "p99 (ms)", "Linhas/s em lote",
                        "Bundle (KiB)", "RSS (MiB)", "Δ RSS (MiB)"], [[
            label, num(m["latency_p50_ms"]), num(m["latency_p95_ms"]), num(m["latency_p99_ms"]),
            num(m["throughput_rows_s"], 0), num(m["model_bytes"]/1024, 1),
            num(m["rss_peak_bytes"]/2**20, 1), num(m["rss_load_and_inference_delta_bytes"]/2**20, 1),
        ] for label,m in profiles])
        lines += ["O p95 usa 512 leituras individuais desde os sensores, em um processo CPU novo e aquecido, com uma thread. "
                  "O tamanho serializado é distinto do RSS de Python e bibliotecas.", ""]

        metric = "cost_per_row" if cls else "rmse"
        lines += ["### Estresse no desenvolvimento", ""]
        lines += table(["Seed", "Custo limpo" if cls else "RMSE limpo (MW)", "Ruído", "Deriva"],
                       [[s["seed"], *[num(s["metrics"][cond][metric],5)
                         for cond in ["prediction", "noise", "drift"]]] for s in best["seeds"]])
        lines += ["Perturbações com amplitude de 10% do desvio de cada sensor no treino. "
                  "Os cenários simulados complementam as partições reais.", ""]

        lines += ["### Legado", ""]
        lines += table(["Modelo", primary_name + " nos folds atuais", "DP", "Métrica de teste publicada"],
                       [[r["model"], num(r["pgad_validation"],5), num(r["seed_sd"],5),
                         num(r["published_test"],5)] for r in item["legacy"]])
    lines += [
        "## Limitações", "",
        "- A confirmação repete seeds nos folds da busca. O DP quantifica variabilidade dos ajustes, e os resultados OOF "
        "refletem as seleções realizadas nesses folds.",
        "- As referências reproduzem hiperparâmetros definidos no estudo original, que já consultou os arquivos oficiais "
        "de Occupancy e o holdout CCPP. O desenvolvimento original também viu minutos hoje reservados por blocos.",
        "- Occupancy cobre poucos dias em uma sala. CCPP valida uma usina em plena carga e usa uma divisão aleatória, "
        "pois os arquivos fornecidos carecem de ordem temporal confiável.",
        "- A medição de inferência é local. CLP e Cortex-M demandam uma implementação e benchmarks no próprio alvo.",
        "",
    ]
    path = REPORTS / "RESULTADOS.md"
    path.write_text("\n".join(lines))
    return path
