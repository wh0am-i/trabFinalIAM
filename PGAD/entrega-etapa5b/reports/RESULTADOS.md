# Resultados medidos do estudo complementar

> Registro histórico da rodada. A seleção para apresentação e submissão consta no [relatório da entrega acadêmica](../../../reports/RELATORIO_DA_ENTREGA.md).

Matheus Covre de Queiroz e Pedro Dias Sartorio · Desafio Final IAM

## Decisão registrada antes dos testes

Escolha exclusivamente por F1 dos folds cronológicos e RMSE no desenvolvimento.

- **OCCUPANCY** · `etapa5a` / `mix-02ab727` (65% additive (raw · drift +10%) + 35% additive (temporal · real)). Bundle SHA-256 `6935327f62b5c5d220910edf71e1755ae1dae83eb4e17c79ca745aa37bd0a8f6`.
- **CCPP** · `etapa5a` / `mix-8495697` (65% vacuum-kernel (raw · real) + 35% local-linear (raw · real)). Bundle SHA-256 `2d1efee194fc3eece9fedc5168e7b57c7103b6a167950d72162d828b60c3eb70`.

O congelamento ocorreu em **16:51:32 BRT**. As métricas oficiais foram gravadas às 17:16:59 (Occupancy) e 17:17:04 (CCPP).

- **Occupancy** · média OOF principal **0,99494**, quatro cortes adicionais **0,99233**, nota **0,99441** e limiar congelado **0,48887823**. Diferença frente à logística original de **-2,29** e **-7,54 p.p. de F1** nos arquivos UCI.
- **CCPP** · validação **2,61875 MW** e holdout **2,75540 MW**. Redução de **22,11%** frente ao Random Forest original. O holdout da Etapa 4 obteve RMSE **0,00047 MW menor**. A decisão permaneceu congelada.

A tabela histórica, a auditoria de cobertura e os benchmarks replicados estão em [Comparativo e metodologia](COMPARATIVO.md).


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

| Família | Dados | F1 a 0,5 | DP | p95 (ms) | Bundle (KiB) | Pareto |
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

| Família | Dados | F1 a 0,5 | DP | p95 (ms) | Bundle (KiB) | Pareto |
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

| Família | Dados | F1 a 0,5 | DP | p95 (ms) | Bundle (KiB) | Pareto |
| --- | --- | --- | --- | --- | --- | --- |
| ensemble | polynomial · real | 0,99088 | 0,00061 | 2,390 | 137,9 | sim |
| xgb | physical · real | 0,98968 | 0,00000 | 1,078 | 53,0 | sim |
| lgbm | physical · real | 0,98879 | 0,00000 | 1,370 | 132,6 |  |
| cat | polynomial · real | 0,98025 | 0,00676 | 1,093 | 46,2 | sim |

**etapa3** · 6 famílias · 491 trials completos e 0 podados · 5 folds · seeds 42, 137, 913.

| Família | Dados | F1 a 0,5 | DP | p95 (ms) | Bundle (KiB) | Pareto |
| --- | --- | --- | --- | --- | --- | --- |
| blend | temporal · real | 0,99364 | 0,00000 | 2,150 | 56,3 | sim |
| xgb | temporal · real | 0,99266 | 0,00000 | 1,310 | 46,1 | sim |
| light-rule | temporal · real | 0,99116 | 0,00000 | 0,837 | 0,4 | sim |
| ensemble | polynomial · real | 0,99088 | 0,00061 | 2,490 | 137,9 |  |
| cat | temporal · real | 0,97897 | 0,00822 | 1,284 | 15,3 |  |
| extra | temporal · real | 0,95305 | 0,00135 | 6,022 | 101,4 |  |

**etapa4** · 15 famílias · 882 trials completos e 0 podados · 5 folds · seeds 42, 137, 913.

| Família | Dados | F1 ponderado | DP | p95 (ms) | Bundle (KiB) | Pareto |
| --- | --- | --- | --- | --- | --- | --- |
| stack-02 | physical · real | 0,97422 | 0,00842 | 2,189 | 2 422,7 | sim |
| calibrated-01 | raw · real | 0,97589 | 0,00498 | 6,390 | 2 942,1 | sim |
| calibrated-03 | raw · real | 0,97109 | 0,00665 | 6,671 | 2 879,9 | sim |
| lgbm-04 | temporal · real | 0,96735 | 0,00078 | 1,481 | 175,9 | sim |
| mix-05 | raw · real | 0,96716 | 0,00709 | 6,550 | 2 942,0 |  |
| mix-06 | raw · real | 0,96697 | 0,00772 | 6,563 | 2 879,8 |  |
| calibrated-07 | raw · real | 0,95796 | 0,01204 | 4,345 | 2 799,1 |  |
| knn-08 | physical · copula +50% | 0,95236 | 0,00854 | 1,272 | 826,1 | sim |

**Etapa 5A** · finalistas com três seeds e confirmação no protocolo adicional. Os p95 abaixo correspondem aos bundles medidos na seleção.

| ID | Família | Visão | F1 principal | F1 adicional | F1 nominal · nota 80/20 | p95 (ms) | Escolhido |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 02ab727071d57b00f9 | mix | temporal | 0,994936 | 0,992330 | 0,994415 | 3,942 | sim |
| 7246fcf48a42419ee8 | mix | temporal | 0,994773 | 0,990577 | 0,993934 | 3,847 |  |
| 8e81fa2ebbc43022be | mix | raw | 0,994433 | 0,990521 | 0,993651 | 3,491 |  |
| b3e5b1f014ca3f5886 | mix | raw | 0,993461 | 0,992949 | 0,993359 | 3,642 |  |
| f6c1681fefdd78f0da | mix | temporal | 0,993628 | 0,990577 | 0,993018 | 3,518 |  |
| d808a84d86b767f938 | additive | temporal | 0,993631 | 0,989935 | 0,992891 | 2,552 |  |
| 1dbde2d078e83d576e | additive | raw | 0,992487 | 0,988791 | 0,991748 | 1,247 |  |
| e5354196652ccdd250 | xgb | temporal | 0,993631 | 0,980415 | 0,990988 | 1,227 |  |
| 3189d03397c2048e20 | blend | temporal | 0,993637 | 0,972554 | 0,989420 | — |  |
| 261388c236cec4f92e | calibrated | raw | 0,989762 | 0,987104 | 0,989230 | — |  |
| d881798c88dbd763d4 | calibrated | raw | 0,986325 | 0,987104 | 0,986481 | — |  |
| 1deaf4339bcd7e9bcd | ensemble | physical | 0,983485 | 0,985899 | 0,983968 | — |  |
| 0594fd29520f0b6e0f | logit | nonlinear | 0,989247 | 0,957362 | 0,982870 | — |  |
| 2d2a23da31d35f6815 | logit | raw | 0,989247 | 0,957362 | 0,982870 | — |  |
| c50d51cd97d4b04d0c | calibrated | raw | 0,986828 | 0,955190 | 0,980500 | — |  |
| 03b13e7a79f687aab4 | lgbm | legacy | 0,991194 | 0,928571 | 0,978669 | — |  |
| 1efa0e10b157d6cc2e | calibrated | raw | 0,984034 | 0,920545 | 0,971337 | — |  |
| 6844cca5d46b8ea8a5 | cat | physical | 0,960553 | 0,987683 | 0,965979 | — |  |
| 219c3ad7816781abcd | knn | physical | 0,969296 | 0,946636 | 0,964764 | — |  |
| 0af8bd9fea8793775a | stack | physical | 0,990560 | 0,787456 | 0,949939 | — |  |
| 16e9a19918d3af1d5f | stack | physical | 0,919838 | 0,986526 | 0,933175 | 0,600 |  |
| 9af248bd564bafc71a | legacy-LogisticRegression | legacy | 0,812931 | 0,861942 | 0,822733 | — |  |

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

Limiar OOF do congelado **0,488878**. Limiar OOF da MLP de referência **0,134060**. Custo por linha calculado com FP × 1 e FN × 3.

Na Etapa 5A, o limiar maximiza F1 nominal OOF. O custo relativo é uma medida de engenharia.

| Partição | Modelo | F1 | Precision | Recall | AUC ROC | AUC PR | FP | FN | Custo/linha |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Blocos reservados | mix-02ab727 | 0,98417 | 0,97159 | 0,99708 | 0,99858 | 0,99260 | 10 | 1 | 0,00774 |
| Blocos reservados | MLP original | 0,98563 | 0,97167 | 1,00000 | 0,99802 | 0,99062 | 10 | 0 | 0,00595 |
| Oficial anterior | mix-02ab727 | 0,94856 | 0,94856 | 0,94856 | 0,98873 | 0,97549 | 50 | 50 | 0,07505 |
| Oficial anterior | MLP original | 0,91111 | 0,93791 | 0,88580 | 0,98978 | 0,97810 | 57 | 111 | 0,14634 |
| Oficial posterior | mix-02ab727 | 0,90394 | 0,91248 | 0,89556 | 0,99471 | 0,97805 | 176 | 214 | 0,08388 |
| Oficial posterior | MLP original | 0,77756 | 0,70793 | 0,86237 | 0,96785 | 0,88141 | 729 | 282 | 0,16151 |

No período oficial posterior, o congelado obteve recall de 89,56%, com 214 falsos negativos e AUC ROC de 0,9947. O F1 foi 0,9039 frente a 0,7776 da MLP reajustada. A recomendação para controle deve considerar o desempenho do limiar em dias representativos da instalação.

### Perfil de inferência

| Modelo | p50 (ms) | p95 (ms) | p99 (ms) | Linhas/s em lote | Bundle (KiB) | RSS (MiB) | Δ RSS (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| mix-02ab727 · exportação equivalente | 0,634 | 0,726 | 0,787 | 218 294 | 10,0 | 501,2 | 19,6 |
| mix-02ab727 · bundle congelado | 3,600 | 3,666 | 3,709 | 56 763 | 15,9 | 500,8 | 19,0 |
| MLP reajustado | 0,936 | 1,039 | 1,067 | 207 540 | 73,5 | 510,0 | 28,2 |

O p95 usa 512 leituras individuais desde os sensores, em um processo CPU novo e aquecido, com uma thread. O tamanho serializado é distinto do RSS de Python e bibliotecas.

### Estresse no desenvolvimento

| Seed | Custo limpo | Ruído | Deriva |
| --- | --- | --- | --- |
| 42 | 0,00294 | 0,00609 | 0,00378 |
| 137 | 0,00294 | 0,00735 | 0,00840 |
| 913 | 0,00294 | 0,00903 | 0,00756 |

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

**etapa4** · 18 famílias · 880 trials completos e 0 podados · 5 folds · seeds 42, 137, 913.

| Família | Dados | RMSE (MW) | DP | p95 (ms) | Bundle (KiB) | Pareto |
| --- | --- | --- | --- | --- | --- | --- |
| mix-05 | raw · real | 2,62828 | 0,00000 | 2,524 | 1 663,5 | sim |
| mix-01 | raw · real | 2,62463 | 0,00000 | 2,850 | 1 663,5 | sim |
| mix-02 | raw · real | 2,62607 | 0,00000 | 2,905 | 1 669,6 | sim |
| mix-03 | raw · real | 2,62660 | 0,00000 | 2,584 | 1 663,5 | sim |
| mix-04 | raw · real | 2,62770 | 0,00000 | 2,637 | 1 669,6 |  |
| vacuum-kernel-06 | raw · real | 2,63632 | 0,00000 | 1,457 | 969,3 | sim |
| vacuum-kernel-07 | raw · real | 2,63632 | 0,00000 | 0,643 | 968,2 | sim |
| vacuum-kernel-08 | raw · real | 2,64514 | 0,00000 | 0,643 | 972,8 | sim |

**Etapa 5A** · finalistas com três seeds e confirmação no protocolo adicional. Os p95 abaixo correspondem aos bundles medidos na seleção.

| ID | Família | Visão | RMSE principal (MW) | RMSE agrupado (MW) | RMSE de seleção (MW) | p95 (ms) | Escolhido |
| --- | --- | --- | --- | --- | --- | --- | --- |
| f6fb3630d7029f427d | mix | raw | 2,618288 | 4,583403 | 2,618288 | 1,063 |  |
| 5b078090fc50fc0789 | mix | raw | 2,618568 | 4,589072 | 2,618568 | 0,978 |  |
| 8495697c31fe45bc81 | mix | raw | 2,618753 | 4,579334 | 2,618753 | 0,956 | sim |
| a1f03fb2b166ac58e7 | mix | raw | 2,618868 | 4,605931 | 2,618868 | 1,015 |  |
| 3ae7e24956df8a82b5 | mix | raw | 2,619073 | 4,580564 | 2,619073 | 1,039 |  |
| 3817209087c63079b3 | mix | raw | 2,624630 | 4,528466 | 2,624630 | 1,017 |  |
| dc22cf79df1aef6f89 | mix | raw | 2,626072 | 4,652194 | 2,626072 | 0,962 |  |
| 7d9b5a10beabe03494 | mix | raw | 2,626599 | 4,546886 | 2,626599 | 0,995 |  |
| aa1e4da65a44c36114 | mix | raw | 2,627702 | 4,686601 | 2,627702 | — |  |
| abf41cd1736489509f | mix | raw | 2,628284 | 4,594123 | 2,628284 | 0,912 |  |
| 217960859b42d7951b | vacuum-kernel | raw | 2,634372 | 4,876674 | 2,634372 | — |  |
| 201c3c39754eb273f2 | local-linear | raw | 2,649182 | 5,153268 | 2,649182 | — |  |
| 5ad0853c095d9729ac | exact-vacuum | raw | 2,661453 | 4,798037 | 2,661453 | — |  |
| b17e02764eea1fe280 | exact-vacuum | raw | 2,690015 | 4,685425 | 2,690015 | — |  |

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

GroupKFold de cinco folds agrupados pelo valor de V em 625 níveis. Esse diagnóstico usa o desenvolvimento e mede transferência entre níveis observados em grupos disjuntos.

| Modelo | RMSE (MW) | MAE (MW) | R² |
| --- | --- | --- | --- |
| mix-8495697 | 4,57933 | 3,49501 | 0,92754 |
| exact-vacuum | 4,68542 | 3,53185 | 0,92414 |
| mix-05 | 4,59412 | 3,48360 | 0,92707 |

### Avaliação congelada

| Partição | Modelo | RMSE (MW) | MAE (MW) | R² | Viés (MW) | p95 abs. erro (MW) |
| --- | --- | --- | --- | --- | --- | --- |
| Holdout 80/20 | mix-8495697 | 2,75540 | 1,75202 | 0,97417 | -0,05227 | 4,59895 |
| Holdout 80/20 | RandomForest original | 3,53336 | 2,52110 | 0,95752 | -0,04802 | 6,34627 |

### Perfil de inferência

| Modelo | p50 (ms) | p95 (ms) | p99 (ms) | Linhas/s em lote | Bundle (KiB) | RSS (MiB) | Δ RSS (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| mix-8495697 · exportação equivalente | 0,792 | 0,926 | 0,956 | 19 198 | 1 661,9 | 504,3 | 22,7 |
| mix-8495697 · bundle congelado | 0,938 | 1,030 | 1,044 | 20 173 | 1 662,1 | 500,8 | 19,2 |
| RandomForest reajustado | 43,093 | 45,568 | 46,568 | 3 396 | 158 129,5 | 807,3 | 325,6 |

O p95 usa 512 leituras individuais desde os sensores, em um processo CPU novo e aquecido, com uma thread. O tamanho serializado é distinto do RSS de Python e bibliotecas.

### Estresse no desenvolvimento

| Seed | RMSE limpo (MW) | Ruído | Deriva |
| --- | --- | --- | --- |
| 42 | 2,61875 | 4,50673 | 4,10509 |
| 137 | 2,61875 | 4,48556 | 4,13410 |
| 913 | 2,61875 | 4,46058 | 4,11977 |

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
