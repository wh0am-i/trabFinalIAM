# Resultados medidos do estudo complementar

> Registro histórico da rodada. A seleção para apresentação e submissão consta no [relatório da entrega acadêmica](../../reports/RELATORIO_DA_ENTREGA.md).

Matheus Covre de Queiroz e Pedro Dias Sartorio · Desafio Final IAM

## Decisão registrada antes dos testes

Seleção pelos cinco folds de desenvolvimento, com confirmação nas seeds 42, 137 e 913. Em Occupancy, 80% XGBoost causal de quatro leituras e 20% regra de iluminância de nove leituras confirmaram F1 OOF de 0,9936368 a 0,5, ante 0,9908794 do comitê anterior. O limiar operacional 0,5167184868544827 minimiza FP + 3 FN nas previsões OOF da seed 42. Em CCPP, o modelo residual local com especialistas por nível de vácuo confirmou RMSE OOF de 2,6900148 MW, ante 3,0598028 MW do comitê anterior. As duas receitas vencedoras usam dados reais. O diagnóstico agrupado de vácuo caracteriza transferência entre níveis; a métrica primária usa os folds originais.

- **OCCUPANCY** · `etapa3` / `blend` (temporal · real). Bundle SHA-256 `7a2ffdece394e4a2de474694488178824733e8d887a9c5aadf0f79f3e312acfb`.
- **CCPP** · `etapa3` / `exact-vacuum` (raw · real). Bundle SHA-256 `3605b9ce95cd0eb18a05656f8f1e887486eb09a19005b409aa9fcd8afae1d3e1`.

## Treinamento e consumo de VRAM

2.5.1+cu124 12.4 NVIDIA GeForce RTX 2070 SUPER (7, 5)

| Execução | Minutos | Pico amostrado processo (MiB) | Pico amostrado placa (MiB) |
| --- | --- | --- | --- |
| 2070-smoke | 1,65 | 166 | 596 |
| 2070-smoke-handoff | 0,85 | 166 | 455 |
| etapa2-base-ccpp | 61,62 | 168 | 599 |
| etapa2-base-occupancy | 24,39 | 250 | 679 |
| etapa2-refino-ccpp | 34,08 | 180 | 825 |
| etapa2-refino-occupancy | 11,11 | 210 | 637 |
| etapa2-refino2-occupancy | 0,58 | 102 | 495 |
| etapa3-referencias-ccpp-consolidacao | 0,10 | 0 | 470 |
| etapa3-referencias-occupancy | 3,56 | 160 | 2381 |

A amostra de VRAM tem intervalo de 2 s. O valor da placa inclui interface gráfica e outros processos. A busca ampla usou FP32, um processo CUDA por vez e zero workers de DataLoader. Na Etapa 3, a RTX também ajustou 24 receitas de kernel ridge denso. As três seeds da referência CfC de CCPP rodaram em processos CUDA concorrentes, com cerca de 164 s até a última seed. A consolidação reutilizou esses folds. Árvores, especialistas locais e inferência usaram CPU.

## Occupancy

### Rodadas e candidatos

**etapa2-base** · 17 famílias · 100 trials completos e 36 podados · 5 folds · seeds 42, 137.

| Família | Dados | F1 (0,5) | DP | p95 (ms) | Bundle (KiB) | Pareto |
| --- | --- | --- | --- | --- | --- | --- |
| xgb | physical · mixup +10% | 0,99140 | 0,00272 | 1,212 | 110,2 | sim |
| lgbm | raw · real | 0,98635 | 0,00000 | 1,365 | 323,7 |  |
| cat | polynomial · real | 0,98397 | 0,00521 | 1,080 | 46,2 | sim |
| knn | polynomial · noise +50% | 0,97808 | 0,00732 | 1,809 | 1 675,4 |  |
| rf | nonlinear · physics +10% | 0,97600 | 0,00728 | 19,200 | 704,8 |  |
| stack | nonlinear · copula +100% | 0,96478 | 0,00433 | 11,138 | 536,8 |  |
| ensemble | raw · local +100% | 0,96217 | 0,01977 | 11,525 | 1 231,5 |  |
| skmlp | polynomial · real | 0,96215 | 0,00255 | 1,111 | 626,2 |  |

**etapa2-refino** · 9 famílias · 58 trials completos e 14 podados · 5 folds · seeds 42, 137, 913.

| Família | Dados | F1 (0,5) | DP | p95 (ms) | Bundle (KiB) | Pareto |
| --- | --- | --- | --- | --- | --- | --- |
| ensemble | polynomial · real | 0,99088 | 0,00061 | 2,312 | 137,9 | sim |
| lgbm | physical · real | 0,98879 | 0,00000 | 1,569 | 132,6 | sim |
| xgb | physical · real | 0,98872 | 0,00000 | 1,214 | 109,2 | sim |
| knn | polynomial · noise +25% | 0,98354 | 0,00333 | 1,734 | 1 396,5 |  |
| cat | polynomial · real | 0,98025 | 0,00676 | 1,082 | 46,2 | sim |
| rf | raw · real | 0,97290 | 0,00128 | 18,902 | 716,0 |  |
| Aluno por destilação física | physical · real | 0,94118 | 0,00306 | 1,150 | 8,8 | sim |
| linear | physical · real | 0,93320 | 0,00000 | 1,031 | 1,6 | sim |

**etapa2-refino2** · 4 famílias · 20 trials completos e 0 podados · 5 folds · seeds 42, 137, 913.

| Família | Dados | F1 (0,5) | DP | p95 (ms) | Bundle (KiB) | Pareto |
| --- | --- | --- | --- | --- | --- | --- |
| ensemble | polynomial · real | 0,99088 | 0,00061 | 2,390 | 137,9 | sim |
| xgb | physical · real | 0,98968 | 0,00000 | 1,078 | 53,0 | sim |
| lgbm | physical · real | 0,98879 | 0,00000 | 1,370 | 132,6 |  |
| cat | polynomial · real | 0,98025 | 0,00676 | 1,093 | 46,2 | sim |

**etapa3** · 6 famílias · 491 trials completos e 0 podados · 5 folds · seeds 42, 137, 913.

| Família | Dados | F1 (0,5) | DP | p95 (ms) | Bundle (KiB) | Pareto |
| --- | --- | --- | --- | --- | --- | --- |
| blend | temporal · real | 0,99364 | 0,00000 | 2,150 | 56,3 | sim |
| xgb | temporal · real | 0,99266 | 0,00000 | 1,310 | 46,1 | sim |
| light-rule | temporal · real | 0,99116 | 0,00000 | 0,837 | 0,4 | sim |
| ensemble | polynomial · real | 0,99088 | 0,00061 | 2,490 | 137,9 |  |
| cat | temporal · real | 0,97897 | 0,00822 | 1,284 | 15,3 |  |
| extra | temporal · real | 0,95305 | 0,00135 | 6,022 | 101,4 |  |

### Ablações

Um valor maior de F1 ou menor de RMSE favorece a variante. As comparações usam os mesmos folds e seeds.

Ablação de destilação em `etapa2-refino`.

| Variante estudo complementar | F1 (0,5) | DP |
| --- | --- | --- |
| Aluno proposto | 0,94118 | 0,00306 |
| Aluno supervisionado | 0,93282 | 0,02356 |
| Aluno sem perda física | 0,92473 | 0,01724 |
| Comitê no treino completo | 0,98160 | 0,00144 |

Controles de síntese observados no primeiro refinamento.

| Família | Receita sintética | F1 (0,5) | Controle pareado | Variante escolhida |
| --- | --- | --- | --- | --- |
| lgbm | physical · mixup +10% | 0,97173 | 0,98879 | no_synthesis |
| xgb | physical · mixup +10% | 0,97997 | 0,98872 | best_real_trial |
| knn | polynomial · noise +25% | 0,98354 | 0,97554 | search_winner |
| rf | nonlinear · local +25% | 0,97276 | 0,96650 | best_real_trial |
| linear | physical · mixup +10% | 0,92898 | 0,93320 | no_synthesis |

O comitê da ablação aprende no treino inteiro de cada fold. O professor que gera alvos suaves aprende em uma partição interna menor e prediz linhas reais que ficaram de fora dela.

### Triagens adicionais

F1 a 0,5 ou RMSE nas propostas da seed inicial. A confirmação reexecuta as finalistas em três seeds. Controles reutilizados aparecem com a mesma partição, receita e seed.

| Subrodada | Receitas registradas | F1 (0,5) |
| --- | --- | --- |
| versoes | 78 | 0,993637 |
| refino | 168 | 0,993151 |
| triagem | 244 | 0,992658 |
| comparador_reutilizado | 1 | 0,990718 |

### Avaliação congelada

Limiar OOF do congelado **0,516718**. Limiar OOF da MLP de referência **0,134060**. Custo por linha calculado com FP × 1 e FN × 3.

| Partição | Modelo | F1 | Precision | Recall | AUC ROC | AUC PR | FP | FN | Custo/linha |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Blocos reservados | blend | 0,96176 | 0,97033 | 0,95335 | 0,99832 | 0,99182 | 10 | 16 | 0,03452 |
| Blocos reservados | MLP original | 0,98563 | 0,97167 | 1,00000 | 0,99802 | 0,99062 | 10 | 0 | 0,00595 |
| Oficial anterior | blend | 0,93542 | 0,94726 | 0,92387 | 0,98730 | 0,96519 | 50 | 74 | 0,10206 |
| Oficial anterior | MLP original | 0,91111 | 0,93791 | 0,88580 | 0,98978 | 0,97810 | 57 | 111 | 0,14634 |
| Oficial posterior | blend | 0,87650 | 0,96647 | 0,80185 | 0,99665 | 0,98352 | 57 | 406 | 0,13074 |
| Oficial posterior | MLP original | 0,77756 | 0,70793 | 0,86237 | 0,96785 | 0,88141 | 729 | 282 | 0,16151 |

No período oficial posterior, o congelado obteve recall de 80,19%, com 406 falsos negativos e AUC ROC de 0,9966. O F1 foi 0,8765 frente a 0,7776 da MLP reajustada. A recomendação para controle deve considerar o desempenho do limiar em dias representativos da instalação.

### Perfil de inferência

| Modelo | p50 (ms) | p95 (ms) | p99 (ms) | Linhas/s em lote | Bundle (KiB) | RSS (MiB) | Δ RSS (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| blend | 1,993 | 2,160 | 2,233 | 94 432 | 56,3 | 509,4 | 27,8 |
| MLP original | 0,936 | 1,039 | 1,067 | 207 540 | 73,5 | 510,0 | 28,2 |

O p95 usa 512 leituras individuais desde os sensores, em um processo CPU novo e aquecido, com uma thread. O tamanho serializado é distinto do RSS de Python e bibliotecas.

### Estresse no desenvolvimento

| Seed | Custo limpo | Ruído | Deriva |
| --- | --- | --- | --- |
| 42 | 0,00399 | 0,00903 | 0,00546 |
| 137 | 0,00399 | 0,00798 | 0,01008 |
| 913 | 0,00399 | 0,00777 | 0,00546 |

Perturbações com amplitude de 10% do desvio de cada sensor no treino. Os cenários simulados complementam as partições reais.

### Legado

| Modelo | F1 (0,5) nos folds atuais | DP | Métrica de teste publicada |
| --- | --- | --- | --- |
| LogisticRegression | 0,86252 | 0,00000 | 0,96919 |
| KNN | 0,98082 | 0,00000 | 0,98146 |
| RandomForest | 0,98179 | 0,00079 | 0,98291 |
| SVM_RBF | 0,54320 | 0,00545 | 0,98000 |
| MLP | 0,82122 | 0,08413 | 0,98571 |
| LNN | 0,94029 | 0,01227 | 0,98291 |

## CCPP

### Rodadas e candidatos

**etapa2-base** · 15 famílias · 92 trials completos e 28 podados · 5 folds · seeds 42, 137.

| Família | Dados | RMSE (MW) | DP | p95 (ms) | Bundle (KiB) | Pareto |
| --- | --- | --- | --- | --- | --- | --- |
| xgb | raw · real | 3,13475 | 0,00000 | 1,093 | 4 928,7 | sim |
| stack | raw · real | 3,19515 | 0,00110 | 43,868 | 120 163,0 |  |
| cat | raw · real | 3,21036 | 0,00053 | 1,022 | 2 059,6 | sim |
| lgbm | raw · real | 3,21279 | 0,00000 | 1,271 | 1 371,7 | sim |
| ensemble | raw · real | 3,27421 | 0,00011 | 42,299 | 120 162,9 |  |
| rf | raw · real | 3,40393 | 0,00025 | 23,353 | 114 020,5 |  |
| extra | raw · local+physics +25% | 3,41645 | 0,00096 | 23,607 | 213 963,0 |  |
| knn | raw · real | 3,75572 | 0,00000 | 1,316 | 383,0 | sim |

**etapa2-refino** · 7 famílias · 52 trials completos e 4 podados · 5 folds · seeds 42, 137, 913.

| Família | Dados | RMSE (MW) | DP | p95 (ms) | Bundle (KiB) | Pareto |
| --- | --- | --- | --- | --- | --- | --- |
| ensemble | raw · real | 3,05980 | 0,00241 | 2,117 | 8 942,1 | sim |
| stack | raw · real | 3,06566 | 0,00608 | 2,185 | 8 942,1 |  |
| cat | raw · real | 3,09162 | 0,00424 | 1,026 | 17 735,5 | sim |
| xgb | raw · real | 3,13475 | 0,00000 | 1,027 | 4 928,7 | sim |
| lgbm | raw · real | 3,16495 | 0,00000 | 1,382 | 2 751,1 | sim |
| Aluno por destilação física | physical · real | 4,12914 | 0,01746 | 1,157 | 42,0 | sim |
| linear | polynomial · real | 4,22161 | 0,00000 | 0,962 | 1,7 | sim |

**etapa3** · 7 famílias · 756 trials completos e 0 podados · 5 folds · seeds 42, 137, 913.

| Família | Dados | RMSE (MW) | DP | p95 (ms) | Bundle (KiB) | Pareto |
| --- | --- | --- | --- | --- | --- | --- |
| exact-vacuum | raw · real | 2,69001 | 0,00000 | 2,136 | 1 553,0 | sim |
| blend | raw · real | 2,72921 | 0,00000 | 3,478 | 2 240,6 |  |
| support-mix | raw · real | 2,73886 | 0,00013 | 5,056 | 10 492,2 |  |
| regimes | raw · real | 2,82599 | 0,00000 | 4,133 | 1 487,4 | sim |
| ensemble | raw · real | 3,05980 | 0,00241 | 2,208 | 8 942,1 |  |
| cat | raw · real | 3,09162 | 0,00424 | 1,008 | 17 735,5 | sim |
| xgb | raw · real | 3,13475 | 0,00000 | 1,149 | 4 928,7 | sim |

### Ablações

Um valor maior de F1 ou menor de RMSE favorece a variante. As comparações usam os mesmos folds e seeds.

Ablação de destilação em `etapa2-refino`.

| Variante estudo complementar | RMSE (MW) | DP |
| --- | --- | --- |
| Aluno proposto | 4,12914 | 0,01746 |
| Aluno supervisionado | 4,13401 | 0,01787 |
| Aluno sem perda física | 4,12930 | 0,01702 |
| Comitê no treino completo | 3,16843 | 0,00367 |

Controles de síntese observados no primeiro refinamento.

| Família | Receita sintética | RMSE (MW) | Controle pareado | Variante escolhida |
| --- | --- | --- | --- | --- |
| linear | polynomial · local+physics +2.5% | 4,22171 | 4,22161 | no_synthesis |

O comitê da ablação aprende no treino inteiro de cada fold. O professor que gera alvos suaves aprende em uma partição interna menor e prediz linhas reais que ficaram de fora dela.

### Triagens adicionais

F1 a 0,5 ou RMSE nas propostas da seed inicial. A confirmação reexecuta as finalistas em três seeds. Controles reutilizados aparecem com a mesma partição, receita e seed.

| Subrodada | Receitas registradas | RMSE (MW) |
| --- | --- | --- |
| combinacoes | 174 | 2,690015 |
| especialistas | 132 | 2,757469 |
| comparador_reutilizado | 1 | 3,063115 |
| arvores | 52 | 2,971743 |
| kernels | 24 | 3,244477 |
| metrica | 178 | 2,893068 |
| triagem | 195 | 3,141906 |

### Níveis de vácuo fora do treino

GroupKFold de cinco folds por valor exato de V em 625 níveis. Esse diagnóstico usa o desenvolvimento e mede transferência entre níveis observados em grupos disjuntos.

| Modelo | RMSE (MW) | MAE (MW) | R² |
| --- | --- | --- | --- |
| exact-vacuum | 4,68542 | 3,53185 | 0,92414 |
| ensemble etapa2-refino | 4,43569 | 3,34865 | 0,93201 |

### Avaliação congelada

| Partição | Modelo | RMSE (MW) | MAE (MW) | R² | Viés (MW) | p95 abs. erro (MW) |
| --- | --- | --- | --- | --- | --- | --- |
| Holdout 80/20 | exact-vacuum | 2,78055 | 1,78983 | 0,97369 | -0,05736 | 4,76370 |
| Holdout 80/20 | RandomForest original | 3,53336 | 2,52110 | 0,95752 | -0,04802 | 6,34627 |

### Perfil de inferência

| Modelo | p50 (ms) | p95 (ms) | p99 (ms) | Linhas/s em lote | Bundle (KiB) | RSS (MiB) | Δ RSS (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| exact-vacuum | 2,107 | 2,196 | 2,233 | 3 878 | 1 553,0 | 504,9 | 23,3 |
| RandomForest original | 43,093 | 45,568 | 46,568 | 3 396 | 158 129,5 | 807,3 | 325,6 |

O p95 usa 512 leituras individuais desde os sensores, em um processo CPU novo e aquecido, com uma thread. O tamanho serializado é distinto do RSS de Python e bibliotecas.

### Estresse no desenvolvimento

| Seed | RMSE limpo (MW) | Ruído | Deriva |
| --- | --- | --- | --- |
| 42 | 2,69001 | 4,61786 | 4,25813 |
| 137 | 2,69001 | 4,60186 | 4,28368 |
| 913 | 2,69001 | 4,59211 | 4,28145 |

Perturbações com amplitude de 10% do desvio de cada sensor no treino. Os cenários simulados complementam as partições reais.

### Legado

| Modelo | RMSE (MW) nos folds atuais | DP | Métrica de teste publicada |
| --- | --- | --- | --- |
| RidgeLinear | 4,33851 | 0,00000 | 4,41670 |
| KNN | 3,62468 | 0,00000 | 3,69440 |
| RandomForest | 3,51069 | 0,00135 | 3,53760 |
| SVR_RBF | 3,88657 | 0,00000 | 3,92170 |
| MLP | 3,72260 | 0,01263 | 3,80620 |
| LNN | 3,78765 | 0,02103 | 3,83960 |

## Limitações

- A confirmação repete seeds nos folds da busca. O DP quantifica variabilidade dos ajustes, e os resultados OOF refletem as seleções realizadas nesses folds.
- As referências reproduzem hiperparâmetros definidos no estudo original, que já consultou os arquivos oficiais de Occupancy e o holdout CCPP. O desenvolvimento original também viu minutos hoje reservados por blocos.
- Occupancy cobre poucos dias em uma sala. CCPP valida uma usina em plena carga e usa uma divisão aleatória, pois os arquivos fornecidos carecem de ordem temporal confiável.
- A medição de inferência é local. CLP e Cortex-M demandam uma implementação e benchmarks no próprio alvo.
