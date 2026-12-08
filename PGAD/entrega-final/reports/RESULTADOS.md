# Resultados consolidados · Etapa 6

> Registro histórico da rodada. A seleção para apresentação e submissão consta no [relatório da entrega acadêmica](../../../reports/RELATORIO_DA_ENTREGA.md).

Decisão selada em **19:50:38 BRT**. O registro fixa modelo, receita, hashes e limiar. Quando uma receita da 5B permanece, a mesma avaliação dessa receita é reaproveitada.

## Cobertura efetiva

| Eixo | Concluídos em triagem | CPU | CUDA | Combinações OOF | Receitas no ranking |
| --- | --- | --- | --- | --- | --- |
| Occupancy | 1146 | 1072 | 74 | 513 | 1428 |
| CCPP | 311 | 311 | 0 | 272 | 529 |

A fila registra 1530 conclusões incluindo confirmação, 2 adiamentos e 2 falhas. Os controles de triagem ficaram distribuídos em 78,7% para Occupancy e 21,3% para CCPP. Os adiamentos pertencem à fila CUDA no corte da triagem. As duas falhas foram limites de tempo em CfC e TabM. Os rankings combinam receitas novas e um subconjunto dirigido do acervo. A busca de misturas calcula combinações OOF com o mesmo alvo e posições por fold. As melhores misturas passam à confirmação.

## Seleção e confirmação comparáveis

Occupancy usa cinco folds progressivos e quatro cortes adicionais. A política padrão aprende o limiar nominal F1 nos outros folds. A segunda usa F1 de validação em cenários adicionais com piso nominal. A nota robusta por protocolo usa 62% de F1 nominal, 13% prequencial, 15% da média de estresses e 10% do pior estresse. A confirmação combina 80% da média de três seeds no protocolo principal e 20% no protocolo alternativo, seed 42. A troca exige ganho robusto de 0,001 e perda nominal de no máximo 0,004 em ambos os protocolos. O custo de FN com peso 3 é um diagnóstico.

O CCPP usa RMSE de cinco folds e transferência entre níveis de vácuo. Uma receita nova precisa reduzir ao menos 0,001 MW no nominal e evitar perda superior a 0,10 MW no agrupado. O teto de elegibilidade em ambos os eixos é p95 mediano de 2 ms. A referência industrial de comparação é 1 ms. Empates práticos favorecem menor p95.

### Occupancy

**9c4a994f5cdeebbb47** · nova receita confirmada · política de limiar nominal.

| Receita | Principal | Alternativo | Nota robusta | DP das seeds | p95 (ms) |
| --- | --- | --- | --- | --- | --- |
| 5B sob protocolo 6 | 0,994936 | 0,992330 | 0,975151 | 0,000460 | 0,726 |
| Entrega final | 0,992665 | 0,990006 | 0,985966 | 0,000000 | 0,618 |

**Composição efetiva da receita**

| Membro | Peso de predição | Entrada | Dados | Ajuste |
| --- | --- | --- | --- | --- |
| Logística aditiva | 75,0% | Luz, CO₂ | +50% de light-domain | 28 nós quadráticos · C 0,159 |
| Logística aditiva | 25,0% | Luz, CO₂ em 12 leituras | Dados reais | 20 nós quadráticos · C 0,032 |

Limiar final **0,4262446182**.

| Estresse · seed 42 | F1 5B | F1 final |
| --- | --- | --- |
| Luz reduzida | 0,90005 | 0,98555 |
| Luz aumentada | 0,93267 | 0,96004 |
| CO₂ reduzido | 0,99361 | 0,99165 |
| Ruído | 0,98832 | 0,98256 |
| Deriva | 0,99315 | 0,99020 |

Os finalistas completos, variantes de limiar e benchmarks estão no dashboard e em [consolidado.json](../../runs/etapa6/consolidado.json).

### CCPP

**551c8db484f02af3d6** · nova receita confirmada.

| Receita | Principal | Alternativo | RMSE de decisão | DP das seeds | p95 (ms) |
| --- | --- | --- | --- | --- | --- |
| 5B sob protocolo 6 | 2,618753 | 4,579334 | 2,618753 | 0,000000 | 0,926 |
| Entrega final | 2,616770 | 4,606623 | 2,616770 | 0,000000 | 0,858 |

**Composição efetiva da receita**

| Membro | Peso de predição | Entrada | Dados | Ajuste |
| --- | --- | --- | --- | --- |
| Kernel por nível de vácuo | 50,0% | AT, V, AP e RH padronizados | Dados reais | 4 nós cúbicos · 9 vizinhos |
| Ridge local | 50,0% | AT, V, AP e RH padronizados | Dados reais | 5 nós cúbicos · 6 vizinhos |

Os finalistas completos, variantes de limiar e benchmarks estão no dashboard e em [consolidado.json](../../runs/etapa6/consolidado.json).

## Avaliação oficial

| Partição | F1 | Precision | Recall | ROC AUC | AUC PR | FP | FN | Custo/leitura |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Blocos temporais | 0,98422 | 0,96893 | 1,00000 | 0,99853 | 0,99238 | 11 | 0 | 0,00655 |
| UCI anterior | 0,96087 | 0,92646 | 0,99794 | 0,98584 | 0,95557 | 77 | 2 | 0,03114 |
| UCI posterior | 0,89267 | 0,80710 | 0,99854 | 0,99574 | 0,98231 | 489 | 3 | 0,05107 |

| Partição | RMSE (MW) | MAE (MW) | R² | Viés (MW) | p95 abs. erro (MW) |
| --- | --- | --- | --- | --- | --- |
| CCPP · 1.906 medições | 2,75880 | 1,75234 | 0,97410 | -0,05511 | 4,60911 |

A exposição histórica inclui o original, Etapa 3, Etapa 4 e Etapa 5B. A inspeção de distribuição abaixo foi produzida após o congelamento da Etapa 6. O arquivo original por linha também teve acesso a minutos reservados no protocolo complementar.

## Distribuição observada por período

| Partição | Leituras | Ocupação | Luz vazia (lux) | Luz ocupada (lux) | CO₂ vazio (ppm) | CO₂ ocupado (ppm) |
| --- | --- | --- | --- | --- | --- | --- |
| development | 5713 | 21,18% | 0,0 | 444,0 | 446,0 | 900,5 |
| academic_blocks | 1680 | 20,42% | 0,0 | 460,0 | 447,0 | 1 045,5 |
| official_earlier | 2665 | 36,47% | 0,0 | 461,0 | 479,2 | 1 038,2 |
| official_later | 9752 | 21,01% | 0,0 | 447,0 | 587,5 | 894,8 |

As medianas por classe mostram mudança de distribuição mesmo após condicionar à ocupação. Luz ambiente, ventilação e rotina são explicações plausíveis. Os sensores e os rótulos disponíveis carecem de observações diretas dessas causas. Uma ROC alta pode coexistir com F1 menor no limiar congelado.

### Diagnóstico de probabilidade após o congelamento

Brier é a média do erro quadrático do escore probabilístico. ECE aproxima a discrepância entre escore médio e frequência observada em dez intervalos uniformes. Ambos dependem do período e foram calculados em cada partição, sem reajuste.

| Partição | Versão | Brier | ECE em 10 faixas | Escore mediano vazio | Escore mediano ocupado | FP | FN | Lux mediano nos FP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Blocos temporais | 5B | 0,00711 | 0,03485 | 0,0102 | 0,9340 | 10 | 1 | 530,5 |
| Blocos temporais | Final | 0,00730 | 0,03056 | 0,0052 | 0,9427 | 11 | 0 | 524,0 |
| UCI anterior | 5B | 0,03481 | 0,05949 | 0,0156 | 0,9291 | 50 | 50 | 420,4 |
| UCI anterior | Final | 0,02874 | 0,04192 | 0,0077 | 0,9397 | 77 | 2 | 419,0 |
| UCI posterior | 5B | 0,02795 | 0,06367 | 0,0541 | 0,9431 | 176 | 214 | 315,2 |
| UCI posterior | Final | 0,02958 | 0,06595 | 0,0519 | 0,9417 | 489 | 3 | 256,0 |

A Etapa 6 testou, em desenvolvimento, a política de limiar nominal e uma política com piso nominal e F1 sob estresses. Modelos calibrados reaproveitados de Etapas 4 e 5 também entraram na triagem. O modelo de entrega usa a política nominal. As medidas acima descrevem seus escores no teste, independentemente das regras utilizadas na escolha.

## Inferência e equivalência

| Modelo final | p50 (ms) | p95 (ms) | p99 (ms) | Três p95 (ms) | Bundle (KiB) | RSS (MiB) | Δ RSS (MiB) | Linhas/s em lote |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Occupancy | 0,508 | 0,618 | 0,639 | 0,635 / 0,618 / 0,610 | 8,6 | 501,1 | 19,7 | 250 655 |
| CCPP | 0,729 | 0,858 | 0,901 | 0,850 / 0,882 / 0,858 | 1 665,7 | 504,3 | 22,7 | 22 127 |

- Occupancy · a seleção mediu p95 1,339 ms. A segunda exportação mediu 0,618 ms. A transformação preservou a receita e restringiu a leitura a luz, CO₂ e data.
- Occupancy · maior diferença numérica observada 2.220e-16 na probabilidade. As classes foram preservadas.
- CCPP · maior diferença numérica observada 1.137e-13 MW.

Benchmark de 512 consultas individuais e uma thread, após aquecimento, em Xeon E5-2697 v3. O tempo cobre atributos, normalização, predição e decisão, com as leituras brutas já disponíveis. O RSS inclui runtime, bibliotecas e bundle. Lote tem até 256 linhas. O original publicou tempo médio por amostra em lote, com protocolo diferente.

## Escopo de engenharia

A evidência de classificação cobre uma sala e poucos dias. A validação de regressão cobre uma planta à plena carga e carece de cronologia operacional. O teste agrupado indica a perda de extrapolação em V. O desempenho de campo depende de coleta externa, controle, comunicação e manutenção dos sensores.
