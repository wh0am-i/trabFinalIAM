"""Update the original presentation in place in memory and save the PGAD copy."""

import importlib.util
import sys

from PIL import Image
from pptx import Presentation
from pptx.util import Inches

from .resultados import HOME, PARTITIONS, REPORTS, approved, chosen, num, pgad_ablation, score_label


def original_style():
    src = HOME.parent / "scripts/gerar_apresentacao.py"
    spec = importlib.util.spec_from_file_location("iam_original_style", src)
    module = importlib.util.module_from_spec(spec)
    previous = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


def write_deck(results):
    style = original_style()
    path = HOME.parent / "reports/IAM_DesafioFinal_Apresentacao.pptx"
    deck = Presentation(path)
    deck.core_properties.title = "Physics-Guided Adaptive Distillation"
    deck.core_properties.author = "Matheus Covre de Queiroz e Pedro Dias Sartorio"
    a, b = (results["tasks"][key] for key in ("occupancy", "ccpp"))
    ba, bb = a["deployment"], b["deployment"]
    fa, fb = a["final"], b["final"]["ccpp"]
    primary_a = fa["academic_blocks"]
    va, vb = approved(a), approved(b)
    release = results.get("stage5b")

    cover = [s for s in deck.slides[0].shapes if s.has_text_frame and s.text.strip()][0]
    for p, value in zip(cover.text_frame.paragraphs, [
        "DESAFIO FINAL DE INTRODUÇÃO AO APRENDIZADO DE MÁQUINA",
        "Physics-Guided\nAdaptive Distillation",
        "Detecção de ocupação com sensores IoT  ·  Potência líquida em ciclo combinado\n"
        + ("Etapa 5B · modelos congelados e inferência em computador de processo" if release
           else "Validação protegida, destilação e inferência em computador de processo"),
        "Matheus Covre de Queiroz  &  Pedro Dias Sartorio\nEngenharia Mecatrônica",
    ], strict=True):
        p.runs[0].text = value

    def page(i, section, title, speaker, timing, notes):
        slide = deck.slides[i - 1]
        for shape in list(slide.shapes):
            element = shape._element
            element.getparent().remove(element)
        for rid, rel in list(slide.part.rels.items()):
            if rel.reltype.endswith("/image"):
                slide.part.drop_rel(rid)
        style.add_header(slide, section, title, i)
        for shape in slide.shapes:
            if shape.has_text_frame and shape.text.startswith("Desafio Final IAM"):
                shape.text_frame.paragraphs[0].runs[0].text = (
                    "Desafio Final IAM · Engenharia Mecatrônica · Physics-Guided Adaptive Distillation"
                )
        slide.notes_slide.notes_text_frame.text = f"{speaker} · {timing}\n{notes}"
        return slide

    def card(slide, left, top, width, height, title, bullets, color=None):
        style.add_card(slide, *map(Inches, (left, top, width, height)), title, bullets,
                       color or style.BLUE)

    def table(slide, left, top, width, height, headers, rows, highlight=()):
        style.add_styled_table(slide, *map(Inches, (left, top, width, height)),
                               headers, rows, set(highlight))

    def graph(slide, axis, name, left, top, width, height, run=None):
        directory = REPORTS / "figuras" / axis if run is None else HOME / "runs" / run / axis / "report"
        image = directory / (name + ".png")
        with Image.open(image) as im:
            if not im.width or not im.height:
                raise ValueError(image)
        style.add_image_fit(slide, image, *map(Inches, (left, top, width, height)))

    def kpi(slide, left, top, width, title, value, detail, color):
        style.add_kpi(slide, *map(Inches, (left, top, width, 2.15)), title, value, detail, color)

    def feat_rows(item, names, sign):
        rows = []
        phase = item["studies"]["etapa2-base"]
        for family in names:
            v = phase["confirmation"][family]["variants"]
            raw = sign * v["raw_control"]["score_mean"]
            phy = sign * v["physical_control"]["score_mean"]
            rows.append([family, num(raw, 4), num(phy, 4), num(sign * (phy - raw), 4)])
        return rows

    def leaderboard(item, sign):
        if release:
            records = [row for row in item["stage5"]["candidates"] if row["bench"]]
            records.sort(key=lambda row: not row["selected"])
            return [[r["id"][:7] + " · " + r["name"], r["view"], num(r["score"], 5),
                     num(r["sd"], 4), num(r["bench"]["latency_p95_ms"]),
                     num(r["bench"]["model_bytes"] / 1024, 1)] for r in records[:6]]
        phase = chosen(item)
        rows = phase["board"][:6]
        return [[r["family"], r["view"], num(-sign * r["selection_loss"], 4),
                 num(r["seed_sd"], 4), num(r["latency_p95_ms"]),
                 num(r["model_bytes"] / 1024, 1)] for r in rows]

    def winner_description(item):
        if release:
            if item is a:
                return "Aditivo cru (65%, deriva +10%) + aditivo causal luz/CO₂ (35%, real)"
            return "Kernel por vácuo (65%) + regressão local (35%), sensores crus e dados reais"
        spec = approved(item)["spec"]
        recipe = spec["method"] + f" (+{100*spec['ratio']:.0f}%)" if spec["ratio"] else "somente reais"
        name = item["winner"]
        if name == "blend" and spec["view"] == "temporal":
            labels = {"xgb": "XGBoost causal", "light-rule": "regra de iluminância", "ensemble": "comitê"}
            name = " + ".join(labels.get(member["model"], member["model"]) for member in spec["members"])
        if name == "exact-vacuum":
            name = "Regressão residual com especialistas por vácuo"
        return f"{name} · {recipe}"

    deck.slides[0].notes_slide.notes_text_frame.text = (
        "Matheus · 0:30\nApresentar a dupla e os dois objetivos. Anunciar a comparação entre "
        "qualidade da previsão, robustez e custo de inferência."
    )
    s = page(2, "Método", "Como os modelos foram comparados", "Matheus", "0:50",
             "Explicar a diferença entre triagem, confirmação e teste congelado. Os dados gerados vinham de cada treino.")
    for x, title, text in [
        (.6, "Desenvolvimento", ["EDA e cinco folds. Ajuste de escalador, gerador e estimador dentro de cada treino.", "Comparação acadêmica com logística/ridge, k-NN, RF e MLP."]),
        (4.74, "Busca e confirmação", ["Optuna com TPE e poda na busca ampla.", "Refinamento com regras causais, métricas de distância e especialistas locais."]),
        (8.88, "Teste congelado", ["Configuração, limiar e bundle registrados antes de abrir os testes.", "Legado reajustado no mesmo protocolo para comparação."]),
    ]:
        card(s, x, 1.5, 3.85, 4.2, title, text)

    s = page(3, "Resultados", "Dois modelos para supervisão de processo", "Matheus", "0:40",
             "Dar o resultado nos blocos e no holdout CCPP. Explicar que a avaliação oficial de ocupação aparece por período.")
    kpi(s, .6, 1.5, 5.9, "Ocupação · blocos reservados", f"F1 {num(primary_a['f1'], 4)}",
        a["winner"] + f" · p95 {num(ba['latency_p95_ms'])} ms", style.BLUE)
    kpi(s, 6.8, 1.5, 5.9, "Usina · holdout 80/20", num(fb["rmse"]) + " MW",
        b["winner"] + f" · R² {num(fb['r2'], 4)} · p95 {num(bb['latency_p95_ms'])} ms", style.EMERALD)
    card(s, .6, 4.0, 12.1, 2.0, "Receitas congeladas", [
        "Occupancy · " + winner_description(a), "CCPP · " + winner_description(b),
        "O trabalho original já havia consultado estas fontes de teste.",
    ])

    s = page(4, "Sensores", "O que cada sistema mede", "Matheus", "0:40",
             "Contrastar uma decisão binária de automação predial com uma saída contínua de potência.")
    table(s, .6, 1.5, 5.9, 3.55, ["Occupancy", "Unidade"], [
        ["Temperatura", "°C"], ["Umidade relativa", "%"], ["Iluminância", "lux"],
        ["CO₂", "ppm"], ["Razão de umidade", "kg/kg de ar seco"], ["Ocupação", "0 ou 1"],
    ], [5])
    table(s, 6.8, 1.5, 5.9, 3.55, ["CCPP", "Unidade"], [
        ["AT · temperatura ambiente", "°C"], ["V · vácuo de exaustão", "cm Hg"],
        ["AP · pressão atmosférica", "mbar"], ["RH · umidade relativa", "%"],
        ["PE · potência elétrica líquida", "MW"],
    ], [4])
    card(s, .6, 5.37, 12.1, 1.45, "Fontes", ["UCI 357 e UCI 294 · CC BY 4.0 · Uma sala e uma usina em plena carga."])

    s = page(5, "Occupancy", "Luz e CO₂ respondem em escalas diferentes", "Matheus", "0:45",
             "Apontar o vínculo de luz com a ocupação, o efeito do ambiente e a ventilação sobre o CO₂.")
    graph(s, "occupancy", "pearson_development", .55, 1.35, 6.0, 4.95)
    graph(s, "occupancy", "sensor_scatter_development", 6.7, 1.45, 6.0, 4.8)

    s = page(6, "Occupancy", "Blocos reservados e validação progressiva", "Matheus", "0:45",
             "Distinguir estratificação por ocupação de blocos e CV cronológica. O período vazio ainda conta para FP.")
    phase = chosen(a)
    table(s, .6, 1.55, 5.6, 3.95, ["Fold", "Treino", "Validação"], [
        [str(i), str(r["n_train"]), str(r["n_validation"])]
        for i, r in enumerate(phase["manifest"]["folds"], 1)
    ])
    card(s, 6.5, 1.55, 6.2, 4.7, "Dependência entre minutos",
         ["Estratos pela prevalência em blocos de 120 observações.", "Reserva de cerca de 20% dos blocos e embargo de 30 observações.",
          "Janelas causais reiniciadas em lacunas acima de 90 s.", "As previsões dos cinco folds se juntam para calcular F1."])

    s = page(7, "Occupancy", "Efeito pareado da engenharia física", "Matheus", "0:40",
             "A diferença troca apenas a visão. O resultado pode mudar conforme o estimador.")
    table(s, .6, 1.55, 6.7, 3.65, ["Família", "Cru", "Físico", "Δ F1"],
          feat_rows(a, ["linear", "knn", "rf", "cat"], 1))
    card(s, 7.6, 1.55, 5.1, 4.2, "Visão física",
         ["Entalpia em kJ/kg de ar seco.", "Pressão de vapor e estimativa de ponto de orvalho.",
          "Interação entre iluminância e CO₂.", "Sensores crus mantidos como controle pareado."])

    s = page(8, "Occupancy", "Calibração dos modelos no desenvolvimento", "Matheus", "0:40",
             "A curva mostra o controle histórico da Etapa 2. Explicar a seleção nominal e os quatro cortes da Etapa 5A."
             if release else "Usar a curva para explicar como foram propostas e podadas as receitas. A seleção usa F1 a 0,5.")
    graph(s, "occupancy", "calibracao_academica", .6, 1.35, 8.0, 5.5)
    card(s, 8.85, 1.75, 3.85, 4.3, "Rodada ampla",
         ["Variação de visão, hiperparâmetros e geração sintética.", "Seeds comuns nos mesmos folds confirmam os melhores candidatos.",
          "Etapa 5A · F1 nominal com ajuste do limiar em outros folds." if release else "F1 com limiar 0,5 para a seleção."])

    s = page(9, "Occupancy", "Comparação finalista na validação", "Matheus", "0:40",
             "Comparar a diferença de qualidade com o desvio entre seeds e o custo de inferência.")
    table(s, .6, 1.5, 12.1, 3.95, ["Receita", "Visão", "F1 · nota 80/20" if release else score_label(a["run"]), "DP", "p95 (ms)", "Bundle (KiB)"],
          leaderboard(a, 1), [0])
    card(s, .6, 5.75, 12.1, 1.16, "Seleção", [winner_description(a)])

    s = page(10, "Occupancy", "Generalização nos três períodos", "Matheus", "1:00",
             "A logística histórica vence nos dois UCI. A Etapa 5B melhora F1 nos dois UCI em relação à Etapa 4. "
             "A reserva de blocos é uma partição PGAD, distinta do teste por linha original."
             if release else "Comparar F1 e custo em todas as partições. O baseline MLP foi reajustado e teve limiar OOF próprio.")
    if release:
        logistic = release["comparison"]["Original"]["occupancy"]
        prior = release["comparison"]["etapa4"]["occupancy"]
        table(s, .6, 1.45, 12.1, 2.35, ["Partição", "F1 Etapa 5B", "F1 Etapa 4", "F1 log. original", "AUC", "FP", "FN"],
              [[PARTITIONS[p], num(v["f1"], 5), num(prior[p]["f1"], 5),
                num(logistic[p]["f1"], 5) if p in logistic else "—",
                num(v["roc_auc"], 4), str(v["fp"]), str(v["fn"])] for p, v in fa.items()], [0])
    else:
        table(s, .6, 1.45, 12.1, 2.35, ["Partição", "F1", "F1 MLP", "AUC", "FP", "FN", "Custo/linha"], [
            [PARTITIONS[p], num(v["f1"], 4), num(a["baseline"]["results"][p]["f1"], 4),
             num(v["roc_auc"], 4), str(v["fp"]), str(v["fn"]), num(v["cost_per_row"], 4)]
            for p, v in fa.items()
        ], [0])
    graph(s, "occupancy", "official_later_diagnostic", .6, 3.95, 12.1, 2.94)

    s = page(11, "Occupancy", "Limiar operacional e custo de erro", "Matheus", "0:50",
             "Mostrar que o limiar maximiza F1 nominal OOF e que o custo é diagnóstico. Passar a palavra a Pedro."
             if release else "Mostrar que a decisão de custo foi feita nas previsões OOF. Passar a palavra a Pedro.")
    graph(s, "occupancy", "threshold_validation", .6, 1.35, 7.8, 5.45)
    card(s, 8.65, 1.75, 4.05, 4.65, "Corte congelado · " + num(a["threshold"], 4), [
        "FP × 1 · iluminação ou HVAC ligado sem ocupação.",
        "FN × 3 · corte de serviço com pessoas presentes.",
        "Escolha por F1 nominal OOF. O custo é um diagnóstico de controle."
        if release else "Pesos relativos de engenharia. Medir custo e controle reais na instalação.",
    ])

    s = page(12, "CCPP", "Temperatura e potência na usina", "Pedro", "0:45",
             "Relacionar temperatura com densidade na admissão. Vácuo representa as condições de condensação.")
    graph(s, "ccpp", "pearson_development", .55, 1.35, 6.0, 4.95)
    graph(s, "ccpp", "sensor_scatter_development", 6.7, 1.45, 6.0, 4.8)

    s = page(13, "CCPP", "Densidade do ar e controle pareado", "Pedro", "0:55",
             "Comentar por que densidade agrega uma transformação física mas usa os mesmos sensores. Comparar o efeito por família.")
    table(s, .6, 1.55, 7.4, 4.0, ["Família", "Cru (MW)", "Físico (MW)", "Redução do RMSE"],
          feat_rows(b, ["linear", "rf", "extra", "cat"], -1))
    card(s, 8.25, 1.55, 4.45, 4.6, "Pré-processamento", [
        "41 duplicatas removidas antes da divisão.",
        "7.621 linhas para CV com cinco folds e 1.906 para avaliação.",
        "Densidade estimada com pressões parciais e temperatura absoluta.",
    ], style.EMERALD)

    ccpp_notes = (
        "A tendência global é ajustada por splines cúbicas e ridge. A regressão local corrige os resíduos. "
        "Especialistas usam o mesmo nível de vácuo quando há suporte nas demais leituras. "
        "A distância ponderada e a janela de vizinhança foram calibradas em OOF."
        if b["run"] != "etapa4" else
        "Comparar RMSE e latência por receita confirmada. Apresentar a arquitetura vencedora, seu suporte "
        "no desenvolvimento e o diagnóstico com níveis de vácuo disjuntos."
    )
    if release:
        ccpp_notes = ("Ensemble residual de duas tendências spline-ridge, com pesos de 65% e 35%. "
                      "Mostrar a correção por kernel na mesma faixa exata de vácuo e a regressão local. "
                      "O candidato com menor RMSE ficou 0,00047 MW à frente no OOF; o adotado teve "
                      "menor p95 e menor erro por grupos no intervalo de tolerância de 0,001 MW.")
    s = page(14, "CCPP", "Calibração e finalistas na validação", "Pedro", "0:55", ccpp_notes)
    graph(s, "ccpp", "tradeoff_finalistas", .55, 1.45, 6.2, 4.9)
    table(s, 6.85, 1.6, 5.9, 4.5, ["Família", "RMSE (MW)", "p95 (ms)"],
          [[row[0],row[2],row[4]] for row in leaderboard(b, -1)], [0])

    s = page(15, "CCPP", "Erro em potência nas 1.906 linhas isoladas", "Pedro", "1:10",
             "A Etapa 5B reduziu o RMSE em 22,11% frente ao RF publicado. A Etapa 4 teve menor RMSE de "
             "holdout por 0,00047 MW. A escolha da Etapa 5B veio da validação."
             if release else "Comparar o congelado com RF reaprendida. Discutir a escala dos erros e a limitação de uma única usina.")
    old = b["baseline"]["results"]["ccpp"]
    power_rows = [(b["winner"], fb), ("RF original reajustada", old)]
    if release:
        history = release["comparison"]
        power_rows = [(b["winner"], fb), ("Etapa 4", history["etapa4"]["ccpp"]["ccpp"]),
                      ("RF original publicado", history["Original"]["ccpp"]["ccpp"])]
    table(s, .6, 1.45, 12.1, 2.13 if release else 1.75, ["Modelo", "RMSE (MW)", "MAE (MW)", "R²", "Viés (MW)"], [
        [label, num(v["rmse"], 5), num(v["mae"], 4), num(v["r2"], 5), num(v["bias"]) if "bias" in v else "—"]
        for label, v in power_rows
    ], [0])
    graph(s, "ccpp", "ccpp_diagnostic", .65, 3.65 if release else 3.25, 12.0, 3.23 if release else 3.62)

    s = page(16, "PGAD", "Aluno, perda física e comitê de professores", "Pedro", "1:10",
             "O comitê da ablação tem acesso ao treino completo de cada fold. Mostrar efeitos medidos de destilação e perda auxiliar.")
    variants = ["search_winner", "student_only", "no_physics_loss", "teacher_only"]
    labels = ["Aluno proposto", "Aluno supervisionado", "Aluno sem perda física", "Comitê de professores"]
    views = [pgad_ablation(item)[1] for item in (a,b)]
    rows = [[label, num(views[0][name]["score_mean"], 4), num(-views[1][name]["score_mean"], 4)]
            for label, name in zip(labels, variants)]
    table(s, .6, 1.55, 12.1, 3.35, ["Ablação OOF", "Occupancy · F1 (0,5)", "CCPP · RMSE (MW)"], rows, [0])
    card(s, .6, 5.15, 12.1, 1.65, "Separação de rótulos", [
        "Professores geram alvos suaves em uma partição real interna excluída de seu ajuste.",
        "A perda auxiliar reconstrói entalpia ou densidade a partir de sensores de treino.",
    ])

    s = page(17, "Inferência", "Latência individual e memória em CPU", "Pedro", "1:05",
             "Os atuais usam splines fundidas, medidas em três processos. A mediana do CCPP ficou abaixo "
             "de 1 ms, com uma execução acima. Explicar paridade numérica e custo de toda a cadeia."
             if release else "Explicar o processo novo com uma thread e o RSS. Comparar o modelo atual e o baseline no mesmo hardware.")
    def cost_row(label, values):
        return [label, num(values["latency_p50_ms"]), num(values["latency_p95_ms"]), num(values["latency_p99_ms"]),
                num(values["model_bytes"]/1024, 1), num(values["rss_peak_bytes"]/2**20, 0)]
    table(s, .6, 1.55, 12.1, 3.25, ["Modelo", "p50 ms", "p95 ms", "p99 ms", "Bundle KiB", "RSS MiB"], [
        cost_row("Sala · exportação equivalente" if release else "Sala · " + a["winner"], ba),
        cost_row("Sala · bundle congelado" if release else "Sala · MLP original",
                 a["deployment_frozen"] if release else a["baseline"]["benchmark"]),
        cost_row("Usina · exportação equivalente" if release else "Usina · " + b["winner"], bb),
        cost_row("Usina · bundle congelado" if release else "Usina · RF original",
                 b["deployment_frozen"] if release else b["baseline"]["benchmark"]),
    ], [0,2])
    card(s, .6, 5.05, 12.1, 1.75, "Medição de uma leitura", [
        "Xeon E5-2697 v3, uma thread, desde sensores brutos até saída, com o contexto causal quando aplicável.",
        "RSS inclui runtime e bibliotecas. A implantação precisa incluir aquisição e acionamento na medição.",
    ])

    s = page(18, "Conclusão", "Recomendação para computador de processo", "Pedro", "1:00",
             "Fechar as duas recomendações e citar o limite de generalização. Receber as perguntas da banca.")
    card(s, .6, 1.5, 5.9, 3.7, "Ocupação · " + a["winner"], [
        f"F1 {num(primary_a['f1'], 4)} nos blocos, p95 {num(ba['latency_p95_ms'])} ms.",
        "A logística original lidera nos dois períodos UCI." if release
        else "Usar o limiar calibrado e monitorar FP, FN e transições na instalação.",
        f"Oficial posterior · recall {num(100*fa['official_later']['recall'],1)}%. Validar antes de comandar HVAC.",
    ])
    card(s, 6.8, 1.5, 5.9, 3.7, "CCPP · " + b["winner"], [
        f"RMSE {num(fb['rmse'])} MW, p95 {num(bb['latency_p95_ms'])} ms.",
        "Usar como estimativa supervisória de potência à plena carga.",
        "RMSE 22,11% abaixo do RF publicado. A Etapa 4 conserva o menor RMSE no holdout."
        if release else "Acompanhar viés e dispersão por faixa de potência.",
    ], style.EMERALD)
    grouped = b.get("grouped_validation")
    generalization = "Aferir toda a cadeia no alvo. CLP e Cortex-M exigem portabilidade e benchmarks próprios."
    if grouped:
        rmse = grouped["results"][b["winner"]]["rmse"]
        generalization = f"Em validação com níveis de vácuo disjuntos, RMSE {num(rmse)} MW. Aferir toda a cadeia no alvo."
    card(s, .6, 5.45, 12.1, 1.4, "Âmbito validado", [generalization])

    s = page(19, "Arguição", "Referências históricas nos mesmos folds", "Dupla", "Reserva",
             "Hiperparâmetros arquivados e histórico de exposição permanecem na interpretação.")
    for x, item, metric in [(.6,a,"F1"),(6.8,b,"RMSE (MW)")]:
        table(s, x, 1.55, 5.9, 4.9, ["Família original", metric+" OOF", "Teste publicado"], [
            [r["model"],num(r["pgad_validation"],4),num(r["published_test"],4)] for r in item["legacy"]])
    s = page(20, "Arguição", "Detecção das transições de ocupação", "Dupla", "Reserva",
             "Atraso mediano condicionado à detecção deve ser interpretado com as perdas.")
    rows = []
    for part, values in fa.items():
        for label, event in values["events"].items():
            rows.append([PARTITIONS[part], "Entrada" if label == "1" else "Saída",
                         str(event["detected"]), str(event["missed"]),
                         num(event["median_delay_seconds"],1) if event["median_delay_seconds"] is not None else "—"])
    table(s,.6,1.5,12.1,4.95,["Partição","Transição","Detectadas","Perdidas","Mediana (s)"],rows)

    s = page(21, "Arguição", "Sensibilidade a ruído e deriva simulados", "Dupla", "Reserva",
             "As amplitudes usam 10% do desvio dos sensores do treino. A simulação é um complemento do teste real.")
    rows = []
    for label, values, metric in [("Occupancy · custo por linha",va,"cost_per_row"),("CCPP · RMSE (MW)",vb,"rmse")]:
        for seed in values["seeds"]:
            rows.append([label, str(seed["seed"]), *[num(seed["metrics"][key][metric],4)
                         for key in ["prediction","noise","drift"]]])
    table(s,.6,1.5,12.1,4.9,["Métrica","Seed","Limpo","Ruído","Deriva"],rows)

    s = page(22, "Arguição", "Fronteiras de qualidade e latência", "Dupla", "Reserva",
             "O losango marca a exportação equivalente, com a mesma métrica OOF e menor latência."
             if release else "A fronteira usa qualidade OOF, p95 e tamanho serializado. As projeções mostram só dois eixos.")
    graph(s, "occupancy", "tradeoff_finalistas", .55, 1.48, 6.05, 5.1)
    graph(s, "ccpp", "tradeoff_finalistas", 6.7, 1.48, 6.05, 5.1)

    s = page(23, "Arguição", "Execução rastreável na RTX 2070 Super", "Dupla", "Reserva",
             "Localizar os artefatos, manifestos, arquivos de configuração e comparações por seed.")
    rows = [[name, num(r["wall_seconds"]/60,1), str(r["peak_pipeline_mib_sampled"]),
             str(r["peak_device_mib_sampled"])] for name,r in results["gpu"].items()
            if name.startswith("etapa2-") and r["exit_code"] == 0]
    if release:
        table(s, .6, 1.5, 12.1, 2.6, ["Etapa", "Conclusões", "Podas", "Adiadas", "Falhas"],
              [["Etapa 4", "14.099", "5.496", "1.044", "6"],
               ["Etapa 5A", "13.314", "—", "768", "1"]])
        card(s, .6, 4.35, 12.1, 2.4, "Registro da Etapa 5A", [
            "14.000 receitas da Etapa 4 reaproveitadas. 118 CUDA adiadas foram concluídas.",
            "RTX 2070 Super em 205 conclusões da nova fila. Inferência no Xeon E5-2697 v3.",
            "Congelamento às 16h51 BRT. O projeto original e etapas anteriores já consultaram os testes.",
        ])
    else:
        table(s, .6, 1.5, 12.1, min(4.4, .52 * (len(rows)+1)),
              ["Execução", "Parede (min)", "Pico processo (MiB)", "Pico placa (MiB)"], rows)
        card(s, .6, 5.9, 12.1, 1.0, "Amostragem", ["VRAM amostrada a cada 2 s. Dados e código identificados por hash."])

    path = REPORTS / "IAM_DesafioFinal_Apresentacao_PGAD.pptx"
    deck.save(path)
    return path
