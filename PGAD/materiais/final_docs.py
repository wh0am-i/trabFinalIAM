"""Academic, reproducibility and study documents for the final submission."""

from .documentacao import table
from .final_data import AXES, FINAL, HOME, PARTS, REPORTS
from .final_deck import name, spec_info
from .resultados import num

PART_LABELS=("Blocos PGAD","UCI anterior","UCI posterior")
AXIS_LABELS={"occupancy":"Occupancy","ccpp":"CCPP"}
EFFECTS={"light_low":"Luz reduzida","light_high":"Luz aumentada","co2":"CO₂ reduzido","noise":"Ruído","drift":"Deriva"}


def md(path, lines):
    path.write_text("\n".join(lines)+"\n")


def comparison(results):
    current=results["stage6"]
    old=results["stage5b"]["comparison"]
    a,b=(current["official"][t] for t in AXES)
    print_a=old["Original"]["occupancy"]
    print_b=old["Original"]["ccpp"]["ccpp"]
    ccpp=b["ccpp"]
    gap=[a[k]["f1"]-print_a[k]["f1"] for k in PARTS[1:]]
    dif=[a[k]["f1"]-current["inherited"]["occupancy"][k]["f1"] for k in PARTS[1:]]
    w=current["winners"]
    lines=["# Resultados oficiais e evolução por etapa","",
        "## Comparação com o projeto original arquivado","",
        f"Occupancy registrou F1 **{num(a[PARTS[1]]['f1'],5)}** e **{num(a[PARTS[2]]['f1'],5)}**. "
        f"As diferenças frente à logística original são **{num(100*gap[0],2)}** e **{num(100*gap[1],2)} p.p.** "
        f"Frente à Etapa 5B, são **{num(100*dif[0],2)}** e **{num(100*dif[1],2)} p.p.**, respectivamente.",
        "",
        f"CCPP registrou **{num(ccpp['rmse'],5)} MW** frente a **{num(print_b['rmse'],5)} MW** publicados "
        f"para Random Forest, uma redução de **{num(100*(1-ccpp['rmse']/print_b['rmse']),2)}%** na mesma "
        f"partição. A Etapa 4 registrou {num(old['etapa4']['ccpp']['ccpp']['rmse'],5)} MW e a Etapa 5B "
        f"registrou {num(current['inherited']['ccpp']['ccpp']['rmse'],5)} MW. "
        f"A receita atual {'foi reaproveitada da Etapa 5B' if w['ccpp'].get('retained') else 'foi escolhida na Etapa 6 pelo protocolo interno'}.",
        "",
        "## Cronologia das métricas","",
        "As primeiras quatro colunas descrevem desenvolvimento. As quatro seguintes contêm avaliação "
        "congelada. OOF designa previsões feitas fora do fold de treinamento.",""]
    timeline=current["timeline"]
    lines += table(list(timeline[0]),[
        [num(v,5) if isinstance(v,float) else v if v is not None else "—" for v in row.values()]
        for row in timeline])
    lines += ["¹ O F1 da Etapa 4 é ponderado por cenários. Na Etapa 5A/5B aparece a nota nominal 80/20. "
        "Na Etapa 6 aparece o F1 nominal principal. O resultado robusto separado é apresentado em RESULTADOS.md.",
        "",
        "O teste interno por linha do original é diferente dos blocos PGAD. No original, a MLP atingiu "
        "F1 0,98571 no teste interno, 0,92331 no UCI anterior e 0,92151 no posterior. A logística obteve "
        "0,96919 no teste interno e liderou a coluna externa original. Os arquivos UCI são os mesmos "
        "nas linhas oficiais da tabela, e as receitas foram ajustadas sob protocolos distintos.",
        "",
        "A referência provém da apresentação e dos CSVs originais preservados na raiz. ",
        "[PPTX original](../../../reports/IAM_DesafioFinal_Apresentacao.pptx) · "
        "[Occupancy original](../../../data/08_reporting/eixo_a_metrics.csv) · "
        "[CCPP original](../../../data/08_reporting/eixo_b_metrics.csv)",
    ]
    md(REPORTS/"COMPARATIVO.md",lines)


def report(results):
    stage=results["stage6"]
    decisions=stage["decision"]
    a,b=(results["tasks"][t] for t in AXES)
    data=stage["winners"]
    lines=["# Resultados consolidados · Etapa 6","",
        f"Decisão selada em **{decisions['sealed_at'][11:19]} BRT**. O registro fixa modelo, receita, "
        "hashes e limiar. Quando uma receita da 5B permanece, a mesma avaliação dessa receita é reaproveitada.",
        "",
        "## Cobertura efetiva",""]
    lines += table(["Eixo","Concluídos em triagem","CPU","CUDA","Combinações OOF","Receitas no ranking"],[
        [AXIS_LABELS[t],stage["by_axis"].get(t,0),stage["by_device"].get(t+"/cpu",0),
         stage["by_device"].get(t+"/cuda",0),stage["ensembles"][t],stage["ranked"][t]] for t in AXES])
    lines += [f"A fila registra {stage['counts'].get('complete',0)} conclusões incluindo confirmação, "
        f"{stage['counts'].get('deferred',0)} adiamentos e {stage['counts'].get('failed',0)} falhas. "
        "Os controles de triagem ficaram distribuídos em 78,7% para Occupancy e 21,3% para CCPP. "
        "Os adiamentos pertencem à fila CUDA no corte da triagem. As duas falhas foram limites de tempo "
        "em CfC e TabM. Os rankings combinam receitas novas e um subconjunto dirigido do acervo. A busca de misturas "
        "calcula combinações OOF com o mesmo alvo e posições por fold. As melhores misturas passam à confirmação.",
        "",
        "## Seleção e confirmação comparáveis","",
        "Occupancy usa cinco folds progressivos e quatro cortes adicionais. A política padrão aprende o limiar "
        "nominal F1 nos outros folds. A segunda usa F1 de validação em cenários adicionais com piso nominal. "
        "A nota robusta por protocolo usa 62% de F1 nominal, 13% prequencial, 15% da média de estresses e "
        "10% do pior estresse. A confirmação combina 80% da média de três seeds no protocolo principal e "
        "20% no protocolo alternativo, seed 42. A troca exige ganho robusto de 0,001 e perda nominal de no "
        "máximo 0,004 em ambos os protocolos. O custo de FN com peso 3 é um diagnóstico.",
        "",
        "O CCPP usa RMSE de cinco folds e transferência entre níveis de vácuo. Uma receita nova precisa "
        "reduzir ao menos 0,001 MW no nominal e evitar perda superior a 0,10 MW no agrupado. O teto de "
        "elegibilidade em ambos os eixos é p95 mediano de 2 ms. A referência industrial de comparação é "
        "1 ms. Empates práticos favorecem menor p95.",
        "",
    ]
    for t in AXES:
        is_cls=t=="occupancy"
        row=data[t]
        base=stage["finalists"][t][0]
        sign=1 if is_cls else -1
        val=lambda x:num(sign*x,6)
        lines += [f"### {AXIS_LABELS[t]}","",
            f"**{row['id']}** · {'receita 5B preservada' if row.get('retained') else 'nova receita confirmada'} · "
            f"política de limiar {row['policy']}." if is_cls else
            f"**{row['id']}** · {'receita 5B preservada' if row.get('retained') else 'nova receita confirmada'}.",""]
        lines += table(["Receita","Principal","Alternativo","Nota robusta" if is_cls else "RMSE de decisão","DP das seeds","p95 (ms)"],[
            [label,val(r["primary"]),val(r["alternate"]),val(r["decision"]),num(r["seed_sd"],6),
             num(r["benchmark"]["latency_p95_ms"])] for label,r in [("5B sob protocolo 6",base),("Entrega final",row)]])
        lines += ["**Composição efetiva da receita**",""]
        spec=row["spec"]
        lines += table(["Membro","Peso de predição","Entrada","Dados","Ajuste"],[
            [name(s),num(w*100,1)+"%",*spec_info(s,t)] for s,w in zip(spec.get("members",[spec]),spec.get("weights",[1.]),strict=True)])
        if is_cls:
            lines += [f"Limiar final **{num(a['threshold'],10)}**.",""]
            lines += table(["Estresse · seed 42","F1 5B","F1 final"],[
                [label,num(base["parts"]["42"]["stress_cv"][k],5),num(row["parts"]["42"]["stress_cv"][k],5)]
                for k,label in EFFECTS.items()])
        lines += ["Os finalistas completos, variantes de limiar e benchmarks estão no dashboard e em "
                  "[consolidado.json](../../runs/etapa6/consolidado.json).",""]
    lines += ["## Avaliação oficial",""]
    lines += table(["Partição","F1","Precision","Recall","ROC AUC","AUC PR","FP","FN","Custo/leitura"],[
        [label,*[r[k] if k in ("fp","fn") else num(r[k],5)
                 for k in ("f1","precision","recall","roc_auc","pr_auc","fp","fn","cost_per_row")]]
        for label,r in zip(PART_LABELS,(a["final"][part] for part in PARTS),strict=True)])
    m=b["final"]["ccpp"]
    lines += table(["Partição","RMSE (MW)","MAE (MW)","R²","Viés (MW)","p95 abs. erro (MW)"],[
        ["CCPP · 1.906 medições",*[num(m[k],5) for k in ("rmse","mae","r2","bias","abs_error_p95")]]])
    lines += ["A exposição histórica inclui o original, Etapa 3, Etapa 4 e Etapa 5B. A inspeção de distribuição "
              "abaixo foi produzida após o congelamento da Etapa 6. O arquivo original por linha também "
              "teve acesso a minutos reservados no protocolo PGAD.","",
              "## Distribuição observada por período",""]
    lines += table(["Partição","Leituras","Ocupação","Luz vazia (lux)","Luz ocupada (lux)","CO₂ vazio (ppm)","CO₂ ocupado (ppm)"],[
        [k,d["n"],num(100*d["prevalence"],2)+"%",*[num(d["medians"][c][s],1)
           for s in ("Light","CO2") for c in ("0","1")]] for k,d in stage["distribution"].items()])
    lines += ["As medianas por classe mostram mudança de distribuição mesmo após condicionar à ocupação. "
        "Luz ambiente, ventilação e rotina são explicações plausíveis. Os sensores e os rótulos disponíveis "
        "carecem de observações diretas dessas causas. Uma ROC alta pode coexistir com F1 menor no limiar congelado.",
        "",
        "### Diagnóstico de probabilidade após o congelamento","",
        "Brier é a média do erro quadrático do escore probabilístico. ECE aproxima a discrepância "
        "entre escore médio e frequência observada em dez intervalos uniformes. Ambos dependem do "
        "período e foram calculados em cada partição, sem reajuste.",
        "",
    ]
    lines += table(["Partição","Versão","Brier","ECE em 10 faixas","Escore mediano vazio",
                    "Escore mediano ocupado","FP","FN","Lux mediano nos FP"],[
        [label,version,num(r["brier"],5),num(r["ece10"],5),num(r["negative_median"],4),
         num(r["positive_median"],4),r["fp_count"],r["fn_count"],
         num(r["fp_light_median"],1) if r["fp_light_median"] is not None else "—"]
        for part,label in zip(PARTS,PART_LABELS,strict=True)
        for version,r in stage["probability_profile"][part].items()])
    lines += [
        "A Etapa 6 testou, em desenvolvimento, a política de limiar nominal e uma política com piso nominal "
        "e F1 sob estresses. Modelos calibrados reaproveitados de Etapas 4 e 5 também entraram na triagem. "
        "O modelo de entrega usa a política nominal. As medidas acima descrevem seus escores no teste, "
        "independentemente das regras utilizadas na escolha.",
        "",
        "## Inferência e equivalência",""]
    rows=[]
    for task in AXES:
        row=data[task]
        b=row["benchmark"]
        versions=row.get("runs",results["stage5b"]["exports"][task]["benchmark_runs"])
        settings=[r["latency_p95_ms"] for r in versions]
        rows.append([AXIS_LABELS[task],*[num(b[f"latency_p{i}_ms"]) for i in (50,95,99)],
                     " / ".join(num(p95) for p95 in settings),num(b["model_bytes"]/1024,1),
                     num(b["rss_peak_bytes"]/2**20,1),num(b["rss_load_and_inference_delta_bytes"]/2**20,1),
                     num(b["throughput_rows_s"],0)])
    lines += table(["Modelo final","p50 (ms)","p95 (ms)","p99 (ms)","Três p95 (ms)","Bundle (KiB)",
                    "RSS (MiB)","Δ RSS (MiB)","Linhas/s em lote"],rows)
    for t in AXES:
        row=data[t]
        errors=list(row.get("official_parity",{}).values())+[row.get("parity",0)]
        if row.get("post_freeze_export"):
            proofs=row["post_freeze_export"]
            errors.extend(proofs["max_error"].values())
            lines += [f"- {AXIS_LABELS[t]} · a seleção mediu p95 {num(row['selection_benchmark']['latency_p95_ms'])} ms. "
                      f"A segunda exportação mediu {num(row['benchmark']['latency_p95_ms'])} ms. "
                      "A transformação preservou a receita e restringiu a leitura a luz, CO₂ e data."]
        if row.get("retained"):
            errors=list(results["stage5b"]["exports"][t]["max_error"].values())
        lines.append(f"- {AXIS_LABELS[t]} · maior diferença numérica observada {max(errors):.3e}"
                     + (" MW." if t=="ccpp" else " na probabilidade. As classes foram preservadas."))
    lines += ["","Benchmark de 512 consultas individuais e uma thread, após aquecimento, em Xeon E5-2697 v3. "
        "O tempo cobre atributos, normalização, predição e decisão, com as leituras brutas já disponíveis. "
        "O RSS inclui runtime, bibliotecas e bundle. Lote tem até 256 linhas. O original publicou tempo "
        "médio por amostra em lote, com protocolo diferente.",
        "",
        "## Escopo de engenharia","",
        "A evidência de classificação cobre uma sala e poucos dias. A validação de regressão cobre uma planta "
        "à plena carga e carece de cronologia operacional. O teste agrupado indica a perda de extrapolação "
        "em V. O desempenho de campo depende de coleta externa, controle, comunicação e manutenção dos sensores.",
    ]
    md(REPORTS/"RESULTADOS.md",lines)


def guides(results):
    record=results["stage6"]
    a,b=(results["tasks"][t] for t in AXES)
    a0=record["official"]["occupancy"]
    b0=record["official"]["ccpp"]["ccpp"]
    prev=results["stage5b"]["comparison"]["Original"]
    lineage=record["winners"]
    intro=["# Guia de estudo · Desafio Final IAM","",
           "Matheus Covre de Queiroz e Pedro Dias Sartorio","",
           "## Resultados que devem estar na ponta da língua",""]
    intro += table(["Métrica","Amostra","Modelo final","Original comparável"],[
        ["F1","UCI anterior",num(a0["official_earlier"]["f1"],5),num(prev["occupancy"]["official_earlier"]["f1"],5)],
        ["F1","UCI posterior",num(a0["official_later"]["f1"],5),num(prev["occupancy"]["official_later"]["f1"],5)],
        ["RMSE","Holdout CCPP",num(b0["rmse"],5)+" MW",num(prev["ccpp"]["ccpp"]["rmse"],5)+" MW"],
        ["p95 CPU","512 leituras Occupancy",num(a["deployment"]["latency_p95_ms"],3)+" ms","Protocolo diferente"],
        ["p95 CPU","512 leituras CCPP",num(b["deployment"]["latency_p95_ms"],3)+" ms","Protocolo diferente"]])
    intro += ["## Receitas efetivamente entregues",""]
    for t in AXES:
        row=lineage[t]
        sign=1 if t=="occupancy" else -1
        spec=row["spec"]
        intro += [f"**{AXIS_LABELS[t]} · {row['id']}.** "
                  + ("Modelo da Etapa 5B preservado." if row.get("retained") else "Modelo confirmado na Etapa 6."),
                  "",
                  f"Principal **{num(sign*row['primary'],6)}**, alternativo **{num(sign*row['alternate'],6)}** "
                  f"e desvio entre seeds **{num(row['seed_sd'],6)}**.",""]
        for z,weight in zip(spec.get("members",[spec]),spec.get("weights",[1.]),strict=True):
            features,source,fitting=spec_info(z,t)
            intro.append(f"- **{num(weight*100,1)}% · {name(z)}.** {features}. {source}. {fitting}. "
                + (f"Escalonador {z.get('scale','standard')}. Peso da classe positiva {num(z.get('positive',1.),5)}. "
                   + (f"Peso relativo de cada exemplo sintético {num(z.get('synthetic_weight',1.),2)}." if z.get("ratio") else "")
                   if t=="occupancy" else
                   f"Distância ponderada `{z.get('metric')}`, largura {z.get('bandwidth')} e ridge local {z.get('ridge')}. "
                   f"Peso da correção residual {z.get('residual_weight',1.)}. "
                   + (f"Kernel com escala {z['length']}, regularização {z['nugget']}, raio {z['exact_radius']} "
                      f"e força máxima {z['exact_strength']}." if z["model"]=="vacuum-kernel" else "")))
        intro += [""]
    intro += [f"O limiar de presença é **{num(a['threshold'],10)}**. No UCI posterior, a AUC ROC foi "
              f"**{num(a0['official_later']['roc_auc'],5)}**, com **{a0['official_later']['fp']} FP** e "
              f"**{a0['official_later']['fn']} FN**. No CCPP, o MAE foi **{num(b0['mae'],5)} MW** e R² "
              f"**{num(b0['r2'],5)}**.","",
              (HOME/"materiais/guia_final.md").read_text()]
    md(FINAL/"GUIA_DE_ESTUDO.md",intro)
    out=["# Guia de arguição · 5 minutos","",
         "Comece pela partição e pela métrica. Em seguida, explique o motivo do resultado e uma limitação "
         "relevante. Use os slides de apoio para tabelas e matrizes completas.",""]
    out += table(["Pergunta provável","Resposta técnica"],[
        ["Superaram o projeto original?",f"Em CCPP, {num(b0['rmse'],5)} MW ante {num(prev['ccpp']['ccpp']['rmse'],5)} MW "
         f"no mesmo holdout. Em Occupancy, cite a comparação por período: {num(a0['official_earlier']['f1'],5)} e "
         f"{num(a0['official_later']['f1'],5)} ante 0,97146 e 0,97933 da logística publicada."],
        ["Por que preservar ou trocar o candidato 5B?",
         "Confirmamos pelo mesmo protocolo e aplicamos piso nominal, transferência e elegibilidade em p95. "
         "Os valores oficiais mediram a decisão já congelada."],
        ["Uma AUC alta resolve a operação?",f"No UCI posterior, AUC {num(a0['official_later']['roc_auc'],5)} e "
         f"{a0['official_later']['fn']} FN no mesmo modelo. AUC avalia a ordenação sobre vários limiares. "
         "A automação usa um ponto de operação."],
        ["Por que evitar split por minuto?", "Minutos vizinhos compartilham estado e grandezas. Os blocos preservam "
         "a dependência e o embargo protege fronteiras. Separar por leitura tende a tornar a tarefa de interpolar mais fácil."],
        ["E se a sala sempre receber luz natural?", "Mude o protocolo de avaliação usando novos períodos rotulados. "
         "Analise luz, CO₂ e transições. O estresse atual é uma simulação, e a distribuição muda entre os períodos reais."],
        ["Como saber se a síntese ajudou?", "Use pares com receita, seed e folds idênticos. A comparação pública mostra "
         "ganhos e perdas dependendo da família e do gerador. Um vencedor com síntese não estabelece causalidade isoladamente."],
        ["Por que destilação deu nome ao projeto?", "Foi a hipótese inicial. O laboratório comparou aluno, professores e "
         "aprendizes supervisionados. O modelo entregue é a receita ganhadora da comparação, que pode pertencer a outra família."],
        ["Como é o kernel de Matérn e por que agrupar por V?", "O kernel atribui pesos semelhantes a pontos próximos "
         "no mesmo nível de V. Um especialista aprende resíduo em torno de uma média de grupo. V ausente aciona a regra local geral."],
        ["Por que o CCPP usa RMSE em vez de MAE?", "O RMSE pesa mais erros grandes de potência. MAE mostra o erro "
         "típico em MW, e R² mede fração explicada da variância. As três métricas aparecem juntas."],
        ["Como aferiram homocedasticidade?", "O gráfico mostra resíduos por potência predita, média e DP por decil. "
         "Variação na dispersão pode sugerir heterocedasticidade. Não é um teste formal nem uma leitura causal."],
        ["Como garantiram equivalência da exportação?", "Comparação numérica com o bundle de referência no "
         "desenvolvimento e nas partições medidas. O código aplica a mesma curva de spline fundida e os mesmos limiares."],
        ["A latência cabe em um CLP?", "Medimos no Xeon em uma thread, com uma leitura por vez. CLP e Cortex-M precisam "
         "de uma implementação no alvo e medição da cadeia completa com aquisição e controle."],
        ["O que confere integridade ao protocolo?", "As partições são fixas. Randomização, escalonadores e síntese ficam "
         "no treino do fold. A receita, limiar e hashes precedem a avaliação. Os testes tiveram exposição histórica documentada."],
        ["O que faria numa extensão?", "Coletaria sala e planta inéditas com regimes documentados. Repetiria avaliação "
         "do congelado e ajustaria política operacional apenas na validação da instalação."],
    ])
    md(FINAL/"GUIA_DE_ARGUICAO.md",out)


def readmes(results):
    lines=["# Entrega definitiva · PGAD","",
        "Matheus Covre de Queiroz e Pedro Dias Sartorio · Desafio Final IAM","",
        "## SIGAA e apresentação","",
        "- [ZIP acadêmico validado](IAM_DesafioFinal_Dupla_MatheusCovre_PedroSartorio.zip)",
        "- [Notebook executado](notebooks/IAM_DesafioFinal_PGAD.ipynb)",
        "- [PPTX com notas](reports/IAM_DesafioFinal_Apresentacao_PGAD.pptx)",
        "- [Guia de estudo](GUIA_DE_ESTUDO.md) e [guia de arguição](GUIA_DE_ARGUICAO.md)",
        "- [Dashboard offline](reports/dashboard.html)",
        "- [Resultados e metodologia](reports/RESULTADOS.md) · [Comparativo com o original](reports/COMPARATIVO.md)",
        "- [Roadmap completo](../ROADMAP.md) · [Auditoria de organização](../LIMPEZA.md)",
        "- [Reprodução](REPRODUCAO.md) · [Verificação](verificacao.json)",
        "",
        "O notebook deve ser aberto com a pasta recursos ao lado. O ZIP contém dependências do notebook, "
        "a apresentação e os dados necessários para reproduzir tabelas e controles acadêmicos em CPU. "
        "As buscas de grande escala permanecem no repositório. A entrega validada anterior está em "
        "[Etapa 5B](../entrega-etapa5b/LEIA-ME.md).",""]
    md(FINAL/"README.md",lines)
    md(FINAL/"REPRODUCAO.md",[
        "# Reprodução da Etapa 6","",
        "## Reexecutar o notebook acadêmico","",
        "Extraia o ZIP. Com Python 3.12, instale as versões fixadas em requirements-notebook.txt, selecione "
        "o kernel desse ambiente no Jupyter e execute todas as células. A pasta recursos contém dados locais, "
        "predições OOF e oficiais arquivadas e o código leve de partição e features. O notebook recalcula "
        "controles clássicos e MLP e reconstrói os resultados arquivados. A execução funciona sem rede e GPU.",
        "",
        "## Materiais e verificação na árvore PGAD","",
        "Use a partir de PGAD com o ambiente local e resultados já congelados. Preserve a estrutura de runs "
        "e as fontes originais da raiz, necessárias aos dados, às referências e aos gráficos históricos.","",
        "```bash",
        "export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1",
        ".venv-2070/bin/python -m materiais.entrega_final",
        ".venv-2070/bin/python -m pytest -q",
        "```","",
        "## Proveniência e inferência","",
        "O treinamento usa o orquestrador da Etapa 5, a fila SQLite, os mesmos folds e seeds, os limites "
        "de horário e as receitas em pgad/etapa6/. A execução foi registrada em runs/etapa6/execucao.log. "
        "Para estudar a busca, consulte os rankings e a fila. O recolhimento de evidências aceita os "
        "artefatos existentes sem reiniciar a busca.",
        "",
        "Os modelos serializados em modelos/ usam as classes desta árvore PGAD. A receita integral, "
        "o manifesto, as versões e o hash do congelado acompanham cada eixo. O arquivo de implantação é "
        "a exportação equivalente. As versões 5B retidas usam o mesmo bundle validado anteriormente. "
        "A comparação de memória separa RSS de runtime e tamanho serializado.",
        "",
        "- [Decisão antes da avaliação](modelos/decisao-validacao.json)",
        "- [Receitas, confirmações e paridade](modelos/perfis-e-paridade.json)",
        "- [Resultados consolidados da fila](../runs/etapa6/consolidado.json)",
        "- [Hashes e ambiente da consolidação](../runs/etapa6/proveniencia.json)",
        "- [Ranking Occupancy](../runs/etapa6/ranking-occupancy.csv)",
        "- [Ranking CCPP](../runs/etapa6/ranking-ccpp.csv)",
    ])
    path=HOME/"README.md"
    text=path.read_text()
    heading="## Entrega definitiva · Etapa 6"
    if heading not in text:
        header,text=text.split("\n",1)
        path.write_text(header+"\n\n"+heading+"\n\nA entrega atual e os resultados estão em "
            "[entrega-final](entrega-final/README.md). O [roadmap](ROADMAP.md) descreve a trajetória completa. "
            "A [Etapa 5B](entrega-etapa5b/LEIA-ME.md) permanece disponível como fallback. "
            "As seções históricas seguintes registram a infraestrutura e a entrega da Etapa 3.\n"+text)


def write_docs(results):
    comparison(results)
    report(results)
    guides(results)
    readmes(results)
    roadmap=HOME/"ROADMAP.md"
    baseline=(HOME/"materiais/roadmap_final.md").read_text()
    stage=results["stage6"]
    final=stage["official"]
    lines=["## Etapa 6 · confirmação e desfecho","",
        f"A decisão de validação foi selada às {stage['decision']['sealed_at'][11:19]} BRT. "
        "As partidas oficiais foram avaliadas depois do congelamento para as receitas novas. As receitas "
        "retidas preservam as medições históricas, com a mesma identidade de modelo.",
        "",
        f"A fila registrou {stage['counts'].get('complete',0)} conclusões, "
        f"{stage['counts'].get('deferred',0)} adiamentos e {stage['counts'].get('failed',0)} falhas. " 
        "A triagem e confirmação usaram CPU e RTX 2070 Super. As misturas reaproveitaram previsões OOF.",
        "",
        "A triagem de Occupancy começou com 31 subconjuntos não vazios de sensores e visões crua, "
        "não linear e temporal em três valores de C. A busca dirigida cruzou estimadores aditivos, "
        "logística L1/L2, características físicas e comparações real/sintético. Redes compactas e "
        "receitas CUDA adiadas participaram junto a candidatos já calibrados e OOF históricos. "
        "O refinamento selecionou vizinhanças de receitas usando apenas o desenvolvimento. "
        "O CCPP explorou Matérn 1/2 e 5/2 além do kernel prévio, variou métricas anisotrópicas, "
        "banda, número de vizinhos e penalizações spline/ridge. O kernel da família anterior "
        "permaneceu na combinação final.",""]
    lines += table(["Eixo","Receita final","Validação principal","Validação adicional","p95 (ms)","Oficial"],[
        [AXIS_LABELS[t],row["id"]+(" · preservada da 5B" if row.get("retained") else ""),
         num(row["primary"] if t=="occupancy" else -row["primary"],6),
         num(row["alternate"] if t=="occupancy" else -row["alternate"],6),
         num(row["benchmark"]["latency_p95_ms"]),
         " / ".join(num(final[t][k]["f1"],5) for k in PARTS[1:]) if t=="occupancy"
         else num(final[t]["ccpp"]["rmse"],5)+" MW"]
        for t,row in stage["winners"].items()])
    lines += ["O comparativo apresenta o original, os resultados oficiais e os valores de desenvolvimento "
              "de cada etapa. O relatório completo separa F1 robusto e nominal, documenta as perdas em "
              "testes e reúne memória, tamanho, latência e paridade.",
              "",
              "- [Tabela histórica](entrega-final/reports/COMPARATIVO.md)",
              "- [Métricas, composição e seleção](entrega-final/reports/RESULTADOS.md)",
              "- [Decisão selada](runs/etapa6/decisao-validacao.json)",
              "- [Confirmações e benchmarks](runs/etapa6/consolidado.json)",
              "- [Documentação de reprodução](entrega-final/REPRODUCAO.md)"]
    if not stage["winners"]["occupancy"].get("retained"):
        old=stage["finalists"]["occupancy"][0]
        new=stage["winners"]["occupancy"]
        f0=stage["inherited"]["occupancy"]["official_later"]
        f1=final["occupancy"]["official_later"]
        lines += ["",f"O Occupancy trocou F1 nominal principal de {num(old['primary'],5)} para "
                   f"{num(new['primary'],5)} e elevou a nota robusta comparável de "
                   f"{num(old['decision'],5)} para {num(new['decision'],5)}. No UCI posterior houve "
                   f"{f0['fn']} → {f1['fn']} FN e {f0['fp']} → {f1['fp']} FP. Os dois limiares "
                   "correspondem a receitas distintas, e a decomposição é descritiva."]
    roadmap.write_text(baseline.rstrip()+"\n\n"+"\n".join(lines)+"\n")
