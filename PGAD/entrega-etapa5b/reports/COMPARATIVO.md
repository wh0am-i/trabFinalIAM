# Comparativo e metodologia · Etapa 5B

> Registro histórico da rodada. A seleção para apresentação e submissão consta no [relatório da entrega acadêmica](../../../reports/RELATORIO_DA_ENTREGA.md).

O congelamento ocorreu em **16:51:32 BRT**. As métricas oficiais foram gravadas às 17:16:59 (Occupancy) e 17:17:04 (CCPP).

- **Occupancy** · média OOF principal **0,99494**, quatro cortes adicionais **0,99233**, nota **0,99441** e limiar congelado **0,48887823**. Diferença frente à logística original de **-2,29** e **-7,54 p.p. de F1** nos arquivos UCI.
- **CCPP** · validação **2,61875 MW** e holdout **2,75540 MW**. Redução de **22,11%** frente ao Random Forest original. O holdout da Etapa 4 obteve RMSE **0,00047 MW menor**. A decisão permaneceu congelada.

## Histórico de métricas

As quatro colunas finais registram partições de avaliação. OOF designa previsões de desenvolvimento.

| Etapa / modelo | F1 de validação | Protocolo Occupancy | RMSE OOF (MW) | F1 blocos reservados | F1 UCI anterior | F1 UCI posterior | RMSE holdout (MW) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Original · logística / Random Forest | 0,97429 | CV histórica por linha | 3,51280 | — | 0,97146 | 0,97933 | 3,53760 |
| Etapa 1 · infraestrutura e smokes | — | Sem ranking comparável | — | — | — | — | — |
| Etapa 2 · base | 0,99140 | F1 OOF a 0,5 · duas seeds | 3,13475 | — | — | — | — |
| Etapa 2 · refino | 0,99088 | F1 OOF a 0,5 · três seeds | 3,05980 | — | — | — | — |
| Etapa 2 · segundo refino | 0,99088 | F1 OOF a 0,5 · três seeds | — | — | — | — | — |
| Etapa 3 | 0,99364 | F1 OOF a 0,5 | 2,69001 | 0,96176 | 0,93542 | 0,87650 | 2,78055 |
| Etapa 4 | 0,97422 | F1 ponderado por cenários¹ | 2,62828 | 0,98563 | 0,93299 | 0,82583 | 2,75493 |
| Etapa 5A · seleção | 0,99441 | F1 nominal · nota 80/20 | 2,61875 | — | — | — | — |
| Etapa 5B · avaliação | 0,99441 | Validação congelada em 5A | 2,61875 | 0,98417 | 0,94856 | 0,90394 | 2,75540 |

¹ Etapa 4 usou 50% nominal e 50% de cenários simulados no Occupancy. As métricas de CV em Occupancy mudam entre as etapas. A logística original tem CV 0,97429 e F1 0,96919 no holdout estratificado por linha. A MLP original tem CV 0,98383 e F1 0,98571 no holdout por linha, 0,92331 e 0,92151 nos UCI. O holdout original por linha tem composição diferente dos Blocos temporais. O RMSE de holdout do CCPP usa a mesma divisão original após deduplicação. Na Etapa 2, o XGBoost de Occupancy com Mixup +10% caiu de 0,99140 em duas seeds para 0,97997 em três.

## Seleção, reuso e exposição histórica

Occupancy tem cinco folds de treino anterior à validação, com embargo de 30 registros. O ajuste de limiar exclui o fold avaliado. O controle prequencial usa apenas os folds precedentes. A nota confirma 80% da média nas três seeds e 20% em quatro cortes adicionais, com embargo de 45 registros. O limiar operacional usa as previsões OOF completas da seed 42. No CCPP, cinco folds embaralhados medem RMSE e cinco grupos de vácuo disjuntos medem extrapolação. Uma faixa predefinida de 0,001 MW tratou pequenas diferenças de RMSE como equivalentes para desempate por p95. O vencedor fez 2,618753 MW, frente ao mínimo de 2,618288 MW, e 4,579334 MW nos grupos disjuntos, frente a 4,583403 MW desse rival. Os p95 de seleção foram 0,956 e 1,063 ms, respectivamente.

O CatBoost da Etapa 4 teve F1 0,990736 na seed 42 no corte arquivado de 0,10, F1 cruzado 0,893548 na mesma seed com recalibração nominal e nota de confirmação 0,933175. O blend da Etapa 3 fez 0,989420 na confirmação equivalente. Em CCPP, Etapas 3, 4 e 5A fizeram 2,690015, 2,628284 e 2,618753 MW nos folds principais. A Etapa 4 preserva seu menor RMSE histórico de holdout. As referências reajustadas e seus hiperparâmetros têm procedência histórica.

Os dois arquivos UCI de Occupancy e o holdout CCPP já haviam sido consultados no projeto original e nas Etapas 3 e 4. O projeto original também viu minutos hoje reservados no holdout estudo complementar por blocos. A Etapa 5A usou apenas o desenvolvimento. A 5B abriu as partições congeladas para produzir o resultado da configuração já escolhida e aferir paridade da tradução algébrica. As exposições históricas limitam a independência como evidência confirmatória. A validação de hiperparâmetros reutiliza folds, e seeds não são repetições independentes de coleta.

## Cobertura efetiva

A Etapa 4 registrou 14.099 conclusões, incluindo 2.660 misturas calculadas em OOF, 5.496 podas, 1.044 adiadas e seis falhas de tempo por trial. Os 1.044 adiamentos pertenciam à fila CUDA da fase C no fim do orçamento. A Etapa 5A concluiu 118 desses registros, 84 em Occupancy e 34 em CCPP. Nenhuma receita CUDA recuperada substituiu as finalistas congeladas.

Na 5A, 13.217 conclusões foram da triagem A, 28 da fila de misturas D e 69 da confirmação F. Foram 205 conclusões CUDA, 768 adiamentos CPU e uma falha por limite individual. Foram reindexadas 14.000 receitas primárias completas da Etapa 4 e calculadas 1.380 misturas OOF de Occupancy e 1.950 de CCPP. Contagens de fila, rankings deduplicados e combinações avaliadas são unidades diferentes.

## Latência da exportação equivalente

| Eixo | Execução | p50 (ms) | p95 (ms) | p99 (ms) | Linhas/s | Três p95 (ms) | KiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Occupancy | Bundle congelado | 3,600 | 3,666 | 3,709 | 56 763 | 3,666, 3,732, 3,534 | 15,9 |
| Occupancy | Exportação equivalente | 0,634 | 0,726 | 0,787 | 218 294 | 0,770, 0,717, 0,726 | 10,0 |
| CCPP | Bundle congelado | 0,938 | 1,030 | 1,044 | 20 173 | 0,998, 1,034, 1,030 | 1 662,1 |
| CCPP | Exportação equivalente | 0,792 | 0,926 | 0,956 | 19 198 | 0,865, 1,111, 0,926 | 1 661,9 |

Cada repetição é um processo novo com uma thread no Xeon E5-2697 v3, 512 leituras individuais após aquecimento, incluindo o pré-processamento e, em Occupancy, a janela causal. A linha usa a medição mediana por p95. Os lotes têm até 256 leituras. O benchmark do notebook reproduz a tabela dos registros medidos. Aquisição física, rede e acionamento ficam fora do intervalo medido.

As splines do Occupancy foram combinadas com os coeficientes da logística, convertidas para polinômios por trecho e avaliadas por Horner. O código compartilha a leitura dos sensores e calcula somente os atributos temporais efetivamente usados. No CCPP, cada tendência cúbica já estava fundida com seus coeficientes ridge. A exportação avalia essas curvas por Horner e preserva o pré-processamento compartilhado e as mesmas correções locais. A remoção do ramo XGBoost de peso zero foi validada para o CatBoost da Etapa 4. O Occupancy desta entrega usa dois membros de peso positivo.

Erro absoluto máximo nas verificações da exportação em Occupancy 3.33e-16 em probabilidade, com zero classes alteradas. Em CCPP, 1.14e-13 MW. A avaliação oficial reporta os bundles selecionados, com saídas equivalentes nas partições auditadas.

Receitas completas e hashes em `../modelos/decisao-validacao.json`, `../modelos/receitas-e-exportacoes.json` e no registro de validação desta entrega.
