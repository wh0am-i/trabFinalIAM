"""Consolidate observed coverage, rankings and limits without reading official tests."""

import json
from collections import Counter

from ..data import HOME
from ..io import atomic

INTRO = """# Exploração final do PGAD

## Auditoria anterior à rodada

A Etapa 2 tem 322 trials completos e 82 podados nos cinco estudos íntegros. A tentativa arquivada anterior à correção do corte de professores contém 84 completos, 28 podados e um em andamento no banco. A execução foi interrompida. A Etapa 3 tem 490 propostas novas de Occupancy e 755 de CCPP, além de dois comparadores reaproveitados. CCPP usou somente dados reais na Etapa 3. Occupancy testou local, mixup, noise, physics e hard a 10% ou 25%. A cobertura anterior em escala completa incluiu ainda SMOTE para classificação, cópula, difusão e local+physics. CTGAN e TVAE aparecem combinados nos smokes, com uma época. O histórico por receita está nos CSVs e bancos em runs e nos manifestos em datasets. Cache gerado, smoke e treino completo são evidências distintas.

A regressão logística arquivada publicou F1 de 0,97146 e 0,97933 nos oficiais, sob o protocolo original. Sua reprodução anterior nos folds progressivos do PGAD obteve 0,86252 a 0,5. A diferença de protocolo, a escolha do limiar e as mudanças de distribuição podem explicar parte da diferença. A combinação da Etapa 3 teve boa AUC no oficial posterior, com recall de 80,19% e 406 FN no ponto de operação congelado.

O PDF acadêmico e os perfis PGAD não fixam p95 numérico. Os orçamentos de 0,1 / 0,5 / 1 / 2 / 5 / 10 ms são referências de implantação. Os testes oficiais foram expostos historicamente. Nesta rodada, os workers leem exclusivamente o desenvolvimento. A avaliação externa é condicionada a um novo congelamento.

## Referências primárias

- TabM e embeddings numéricos inspiram a cobertura neural de baixa dimensão. [Artigo TabM](https://proceedings.iclr.cc/paper_files/paper/2025/hash/c1ba41c694834aeef91ae161711d4939-Abstract-Conference.html)
- A projeção métrica local com amostragem de vizinhos é uma variante própria inspirada em ModernNCA. [Artigo ModernNCA](https://arxiv.org/abs/2407.03257)
- RealMLP e TabR orientam os controles de embeddings e vizinhança. As implementações integrais dessas duas arquiteturas ficam fora da cobertura da execução. [RealMLP](https://proceedings.neurips.cc/paper_files/paper/2024/hash/2ee1c87245956e3eaa71aaba5f5753eb-Abstract-Conference.html) · [TabR](https://proceedings.iclr.cc/paper_files/paper/2024/hash/4ef594af0d9a519db8fb292452c461fa-Abstract-Conference.html)

## Protocolo

A etapa de cobertura cruza os geradores aplicáveis de linhas com proporções e visões instantâneas. Bancos de até 1.000% são produzidos no treino do fold. Para cada dose, a seleção segue a mesma permutação reproduzível do banco. A deriva perturba blocos de treino. SMOTE aplica-se à classificação. Síntese por linha aplica-se a modelos instantâneos. Os modelos híbridos físicos exigem os atributos físicos. As medidas por seed e fold ficam no SQLite e as curvas nos arquivos NPZ.

Occupancy usa F1 ponderado nos cenários predefinidos de desenvolvimento (50% nominal, 23% redução de luz, 10% aumento de luz, 8% ventilação simulada, 4,5% ruído, 4,5% deriva). O ponto de operação usado para comparar cada fold é ajustado nas previsões dos demais folds. Esse diagnóstico interno ainda compartilha amostras de treino entre ajustes base. O ponto congelado usa OOF em todo o desenvolvimento. CCPP usa RMSE nominal e mede transferência entre grupos de valores de vácuo.

A compressão mensura fusão/float32 dos coeficientes logísticos, árvores reduzidas e redes menores. A destilação PGAD faz parte da matriz. A matriz de implantação inclui exportação ONNX da logística quando o runtime está instalado e fusão algébrica das splines de CCPP. Os benchmarks incluem pré-processamento. [ONNX Runtime](https://onnxruntime.ai/docs/api/python/api_summary.html)
"""


def progress_report(queue,status):
    lines=[INTRO,"## Estado observado", "",
           f"Atualizado em {status['updated']}. Fase {status['phase']}.",
           "",f"Enfileiramento e resultados {status['counts']}.",""]
    for task in ("occupancy","ccpp"):
        rows=queue.db.execute("""SELECT phase,spec,state FROM trials WHERE task=? AND state IN
                              ('complete','pruned','failed','deferred')""",(task,)).fetchall()
        matrix=Counter()
        for row in rows:
            s=json.loads(row["spec"])
            method=s.get("method","local") if s.get("ratio") else "real"
            matrix[(s["model"],s["view"],method,s.get("ratio",0),row["state"])]+=1
        lines += [f"### {task.upper()}","",
            "| Ranking provisório | Fase | Objetivo CV | Nominal | Receita |","|---|---|---:|---:|---|"]
        for i,row in enumerate(queue.candidates(task,limit=12),1):
            s=json.loads(row["spec"]); out=json.loads(row["result"])
            name=s.get("family",s["model"])
            value=-row["score"] if task=="ccpp" else row["score"]
            nominal=out["nominal"]
            lines.append(f"| {i} | {row['phase']} | {value:.6f} | {nominal:.6f} | {name}, {s['view']}, {s.get('method','local')}, {s.get('ratio',0):g} |")
        lines += ["","| Arquitetura | Visão | Gerador | Razão | Estado | Registros |",
                  "|---|---|---|---:|---|---:|"]
        for (model,view,method,ratio,state),count in sorted(matrix.items()):
            lines.append(f"| {model} | {view} | {method} | {ratio:g} | {state} | {count} |")
        lines.append("")
    from .worker import ROOT
    final=ROOT/"final-report.md"
    if final.exists():
        lines += ["",final.read_text()]
    with atomic(HOME/"EXPLORACAO_FINAL.md","w") as output:
        output.write("\n".join(lines)+"\n")
