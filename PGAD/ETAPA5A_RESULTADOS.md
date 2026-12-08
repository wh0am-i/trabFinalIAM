# Etapa 5A • Última otimização computacional

Atualizado em 2026-12-06T16:51:32.219856-03:00. Corte de treino às 17h05 e consolidação até 17h15, horário de Brasília.

## Objetivo e proteção das partições

Na Etapa 4, Occupancy maximizou F1 ponderado por cenários (50% nominal e 50% de perturbações), com 80% do resultado principal e 20% de quatro cortes adicionais na decisão final. O limiar 0,10 também maximizou o F1 ponderado. O custo FP+3FN foi reportado como diagnóstico.

A Etapa 5A maximiza o F1 nominal. A triagem ajusta o corte nos outros folds e verifica também um corte aprendido apenas em previsões anteriores, com 0,5 até haver exemplos positivos precedentes. Para a confirmação, a nota usa 80% da média das três seeds nos cinco folds principais e 20% do resultado nos quatro cortes cronológicos com embargo de 45 leituras. Ruído, deriva e variações de luz e CO₂ são diagnósticos. CCPP minimiza RMSE de validação e usa grupos de vácuo disjuntos como controle.

Os folds reutilizados têm treinamento anterior à validação em Occupancy. A escolha do ponto operacional usa OOF da seed 42 e fica congelada no estimador dessa seed. A sobreposição de dados de treino entre folds e entre os dois protocolos limita estimativas de generalização. Os testes oficiais foram acessados historicamente no projeto e em rodadas anteriores. A Etapa 5A trabalha com desenvolvimento interno.

## Trabalho executado

Fila nova {'complete': 13314, 'deferred': 768, 'failed': 1}. Receitas de seed 42 reaproveitadas por eixo {'occupancy': 7090, 'ccpp': 6910}.

| Eixo | Receitas classificadas | Configurações novas concluídas | Ocorrências CUDA novas | CUDA adiadas da Etapa 4 completadas |
|---|---:|---:|---:|---:|
| occupancy | 15544 | 7133 | 144 | 84 |
| ccpp | 14940 | 6181 | 61 | 34 |

## OCCUPANCY

| ID | Família | Origem | F1 ou RMSE de triagem | F1 prequencial | Limiar |
|---|---|---|---:|---:|---:|
| 7246fcf48a42419ee8 | mix | D | 0.995586 | 0.996075 | 0.49854190 |
| 8e81fa2ebbc43022be | mix | D | 0.995590 | 0.993157 | 0.60800773 |
| 02ab727071d57b00f9 | mix | D | 0.994610 | 0.995582 | 0.48887823 |
| f6c1681fefdd78f0da | mix | D | 0.994610 | 0.993157 | 0.57997554 |
| b3e5b1f014ca3f5886 | mix | D | 0.994129 | 0.994129 | 0.55906669 |
| eb927603b51f770e60 | mix | D | 0.994123 | 0.994123 | 0.51793699 |
| 4f9e70f1552a88b0bb | mix | D | 0.994123 | 0.993637 | 0.55813220 |
| 126915993eef567e93 | mix | D | 0.994129 | 0.993157 | 0.60390220 |
| 7c45c97b66542c3ef7 | mix | D | 0.994129 | 0.993157 | 0.60501510 |
| 08146c8e1bf1a2db9f | mix | D | 0.994123 | 0.993157 | 0.59649207 |
| a59dd8795eb3b955d1 | mix | D | 0.994123 | 0.993157 | 0.57473208 |
| 0549799abb4b76b634 | mix | D | 0.993637 | 0.994129 | 0.57981368 |

Etapa 4, mesmo protocolo F1. Limiar congelado 0.100000, F1 0.990736. Limiar recalibrado por F1 0.11968352, F1 cruzado 0.893548.

A versão original da logística usava RobustScaler, ponderação de classes e interações físicas, com divisão estratificada por leitura. A comparação histórica está em runs/etapa4/logistica-diagnostico.json. A Etapa 5A avalia ajustes da família apenas nas partições internas.
Logística histórica reajustada nos folds estudo complementar, F1 0.812931, F1 a 0,5 0.862522, F1 prequencial 0.803163.

| ID | Família | Objetivo confirmado | Alternativo | Seeds | p95 CPU, ms |
|---|---|---:|---:|---:|---:|
| 02ab727071d57b00f9 | mix | 0.994415 | 0.992330 | 3 | 3.942 |
| 7246fcf48a42419ee8 | mix | 0.993934 | 0.990577 | 3 | 3.847 |
| 8e81fa2ebbc43022be | mix | 0.993651 | 0.990521 | 3 | 3.491 |
| b3e5b1f014ca3f5886 | mix | 0.993359 | 0.992949 | 3 | 3.642 |
| f6c1681fefdd78f0da | mix | 0.993018 | 0.990577 | 3 | 3.518 |
| d808a84d86b767f938 | additive | 0.992891 | 0.989935 | 3 | 2.552 |
| 1dbde2d078e83d576e | additive | 0.991748 | 0.988791 | 3 | 1.247 |
| e5354196652ccdd250 | xgb | 0.990988 | 0.980415 | 3 | 1.227 |
| 3189d03397c2048e20 | blend | 0.989420 | 0.972554 | 3 | — |
| 261388c236cec4f92e | calibrated | 0.989230 | 0.987104 | 3 | — |
| d881798c88dbd763d4 | calibrated | 0.986481 | 0.987104 | 3 | — |
| 1deaf4339bcd7e9bcd | ensemble | 0.983968 | 0.985899 | 3 | — |
| 0594fd29520f0b6e0f | logit | 0.982870 | 0.957362 | 3 | — |
| 2d2a23da31d35f6815 | logit | 0.982870 | 0.957362 | 3 | — |
| c50d51cd97d4b04d0c | calibrated | 0.980500 | 0.955190 | 3 | — |
| 03b13e7a79f687aab4 | lgbm | 0.978669 | 0.928571 | 3 | — |
| 1efa0e10b157d6cc2e | calibrated | 0.971337 | 0.920545 | 3 | — |
| 6844cca5d46b8ea8a5 | cat | 0.965979 | 0.987683 | 3 | — |
| 219c3ad7816781abcd | knn | 0.964764 | 0.946636 | 3 | — |
| 0af8bd9fea8793775a | stack | 0.949939 | 0.787456 | 3 | — |
| 16e9a19918d3af1d5f | stack | 0.933175 | 0.986526 | 3 | 0.600 |
| 9af248bd564bafc71a | legacy-LogisticRegression | 0.822733 | 0.861942 | 3 | — |

Escolha de validação **mix**, ID 02ab727071d57b00f9. Paridade do bundle otimizado 0.0. A receita integral, os folds e os benchmarks estão em runs/etapa5a/finalistas.json.

## CCPP

| ID | Família | Origem | F1 ou RMSE de triagem | F1 prequencial | Limiar |
|---|---|---|---:|---:|---:|
| f6fb3630d7029f427d | mix | D | 2.618288 | — | — |
| 5b078090fc50fc0789 | mix | D | 2.618568 | — | — |
| 8495697c31fe45bc81 | mix | D | 2.618753 | — | — |
| a1f03fb2b166ac58e7 | mix | D | 2.618868 | — | — |
| 3ae7e24956df8a82b5 | mix | D | 2.619073 | — | — |
| ba64a3712bcc880a24 | mix | D | 2.619106 | — | — |
| 51531b742a30a8a069 | mix | D | 2.619598 | — | — |
| 55ef255d77b612dc71 | mix | D | 2.619830 | — | — |
| f928e69d6b4a103a5d | mix | D | 2.620054 | — | — |
| 717a687ab5dfdccd0d | mix | D | 2.620063 | — | — |
| b0419bdbf1bf0484fb | mix | D | 2.620071 | — | — |
| ce0af670330fefb5e4 | mix | D | 2.620130 | — | — |

Etapa 4 nos mesmos folds, RMSE 2.628284 MW. O resultado já publicado de 2,75493 MW no holdout CCPP permanece preservado.

| ID | Família | Objetivo confirmado | Alternativo | Seeds | p95 CPU, ms |
|---|---|---:|---:|---:|---:|
| f6fb3630d7029f427d | mix | 2.618288 | 4.583403 | 3 | 1.063 |
| 5b078090fc50fc0789 | mix | 2.618568 | 4.589072 | 3 | 0.978 |
| 8495697c31fe45bc81 | mix | 2.618753 | 4.579334 | 3 | 0.956 |
| a1f03fb2b166ac58e7 | mix | 2.618868 | 4.605931 | 3 | 1.015 |
| 3ae7e24956df8a82b5 | mix | 2.619073 | 4.580564 | 3 | 1.039 |
| 3817209087c63079b3 | mix | 2.624630 | 4.528466 | 3 | 1.017 |
| dc22cf79df1aef6f89 | mix | 2.626072 | 4.652194 | 3 | 0.962 |
| 7d9b5a10beabe03494 | mix | 2.626599 | 4.546886 | 3 | 0.995 |
| aa1e4da65a44c36114 | mix | 2.627702 | 4.686601 | 3 | — |
| abf41cd1736489509f | mix | 2.628284 | 4.594123 | 3 | 0.912 |
| 217960859b42d7951b | vacuum-kernel | 2.634372 | 4.876674 | 3 | — |
| 201c3c39754eb273f2 | local-linear | 2.649182 | 5.153268 | 3 | — |
| 5ad0853c095d9729ac | exact-vacuum | 2.661453 | 4.798037 | 3 | — |
| b17e02764eea1fe280 | exact-vacuum | 2.690015 | 4.685425 | 3 | — |

Escolha de validação **mix**, ID 8495697c31fe45bc81. Paridade do bundle otimizado 1.1368683772161603e-13. A receita integral, os folds e os benchmarks estão em runs/etapa5a/finalistas.json.

## Instruções para a Etapa 5B

A decisão em runs/etapa5a/decisao-validacao.json contém hashes do estimador, manifesto, receita e limiar. O arquivo finalistas.json mantém os resultados de confirmação e os caminhos. Se disponível, a decisão da Etapa 4 permanece como fallback integral.

Execute a avaliação apenas depois de conferir o congelamento. O comando verifica hashes e usa as partições oficiais só para predição.

    cd /media/ssd/trabFinalIAM/estudo complementar
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv-2070/bin/python -m estudo complementar.etapa5.release evaluate

Após a avaliação, gere os materiais em entrega-etapa5b.

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv-2070/bin/python -m estudo complementar.etapa5.release materials

Na Etapa 5B, revise os rótulos de F1 e os textos sobre o corte do modelo. Verifique o notebook extraído, o PPTX, os filtros do dashboard e a atualização do guia com as métricas oficiais. Os artefatos das Etapas 3 e 4 ficam em seus caminhos originais.
