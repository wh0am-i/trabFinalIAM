# Etapa 5A • Última otimização computacional

Atualizado em 2026-12-06T16:20:40.434116-03:00. Corte de treino às 17h05 e consolidação até 17h15, horário de Brasília.

## Objetivo e proteção das partições

Na Etapa 4, Occupancy maximizou F1 ponderado por cenários (50% nominal e 50% de perturbações), com 80% do resultado principal e 20% de quatro cortes adicionais na decisão final. O limiar 0,10 também maximizou o F1 ponderado. O custo FP+3FN foi reportado como diagnóstico.

A Etapa 5A maximiza o F1 nominal. A triagem ajusta o corte nos outros folds e verifica também um corte aprendido apenas em previsões anteriores, com 0,5 até haver exemplos positivos precedentes. Para a confirmação, a nota usa 80% da média das três seeds nos cinco folds principais e 20% do resultado nos quatro cortes cronológicos com embargo de 45 leituras. Ruído, deriva e variações de luz e CO₂ são diagnósticos. CCPP minimiza RMSE de validação e usa grupos de vácuo disjuntos como controle.

Os folds reutilizados têm treinamento anterior à validação em Occupancy. A escolha do ponto operacional usa OOF da seed 42 e fica congelada no estimador dessa seed. A sobreposição de dados de treino entre folds e entre os dois protocolos limita estimativas de generalização. Os testes oficiais foram acessados historicamente no projeto e em rodadas anteriores. A Etapa 5A trabalha com desenvolvimento interno.

## Trabalho executado

Fila nova {}. Receitas de seed 42 reaproveitadas por eixo {'occupancy': 7090, 'ccpp': 6910}.

| Eixo | Receitas classificadas | Configurações novas concluídas | Ocorrências CUDA novas | CUDA adiadas da Etapa 4 completadas |
|---|---:|---:|---:|---:|
| occupancy | 7090 | 0 | 0 | 0 |
| ccpp | 6910 | 0 | 0 | 0 |

## OCCUPANCY

| ID | Família | Origem | F1 ou RMSE de triagem | F1 prequencial | Limiar |
|---|---|---|---:|---:|---:|
| 3189d03397c2048e20 | blend | etapa4/A | 0.993637 | 0.993637 | 0.50623921 |
| e5354196652ccdd250 | xgb | etapa4/B | 0.993631 | 0.993631 | 0.53362998 |
| 8ca494892bc1ebce4a | mix | etapa4/D | 0.993624 | 0.993624 | 0.54088734 |
| 414686efe09f398027 | mix | etapa4/D | 0.993157 | 0.993631 | 0.49745080 |
| d2fc6211ca75dc6e73 | mix | etapa4/D | 0.993151 | 0.992622 | 0.49044964 |
| de7cbbb32c542b119a | mix | etapa4/D | 0.992665 | 0.992665 | 0.55742990 |
| f5bbb9e790378e377c | additive | etapa4/C | 0.993157 | 0.987846 | 0.54580582 |
| fe0df9d96bc9ee44c9 | xgb | etapa4/C | 0.992180 | 0.990700 | 0.31295006 |
| 19f46f8125c51b2b10 | xgb | etapa4/B | 0.992180 | 0.989205 | 0.28672335 |
| 58dc16825f583db587 | xgb | etapa4/C | 0.992172 | 0.989205 | 0.34993993 |
| 7af6382fc594524af6 | mix | etapa4/D | 0.991703 | 0.991703 | 0.45505152 |
| 86b904748941cf113c | mix | etapa4/D | 0.992665 | 0.986125 | 0.39553976 |

Etapa 4, mesmo protocolo F1. Limiar congelado 0.100000, F1 0.990736. Limiar recalibrado por F1 0.11968352, F1 cruzado 0.893548.

A versão original da logística usava RobustScaler, ponderação de classes e interações físicas, com divisão estratificada por leitura. A comparação histórica está em runs/etapa4/logistica-diagnostico.json. A Etapa 5A avalia ajustes da família apenas nas partições internas.
Logística histórica reajustada nos folds PGAD, F1 0.812931, F1 a 0,5 0.862522, F1 prequencial 0.803163.

| ID | Família | Objetivo confirmado | Alternativo | Seeds | p95 CPU, ms |
|---|---|---:|---:|---:|---:|
| 16e9a19918d3af1d5f | stack | 0.933175 | 0.986526 | 3 | 0.756 |

Escolha de validação **stack**, ID 16e9a19918d3af1d5f. Paridade do bundle otimizado 0.0. A receita integral, os folds e os benchmarks estão em runs/etapa5a/finalistas.json.

## CCPP

| ID | Família | Origem | F1 ou RMSE de triagem | F1 prequencial | Limiar |
|---|---|---|---:|---:|---:|
| 3817209087c63079b3 | mix | etapa4/D | 2.624630 | — | — |
| dc22cf79df1aef6f89 | mix | etapa4/D | 2.626072 | — | — |
| 7d9b5a10beabe03494 | mix | etapa4/D | 2.626599 | — | — |
| aa1e4da65a44c36114 | mix | etapa4/D | 2.627702 | — | — |
| abf41cd1736489509f | mix | etapa4/D | 2.628284 | — | — |
| feb9bc64472c944bf4 | mix | etapa4/D | 2.628654 | — | — |
| 33d05434aa140855a8 | mix | etapa4/D | 2.628764 | — | — |
| e5c5f35edb5f64b1e3 | mix | etapa4/D | 2.628868 | — | — |
| 0662ebdbff9c98ca35 | mix | etapa4/D | 2.628870 | — | — |
| 9c9b7f805ffa8683ae | mix | etapa4/D | 2.628932 | — | — |
| e9f750269004b0a1d0 | mix | etapa4/D | 2.629265 | — | — |
| 4ac21ec8e32099193e | mix | etapa4/D | 2.629734 | — | — |

Etapa 4 nos mesmos folds, RMSE 2.628284 MW. O resultado já publicado de 2,75493 MW no holdout CCPP permanece preservado.

| ID | Família | Objetivo confirmado | Alternativo | Seeds | p95 CPU, ms |
|---|---|---:|---:|---:|---:|
| abf41cd1736489509f | mix | 2.628284 | 4.594123 | 3 | 1.287 |

Escolha de validação **mix**, ID abf41cd1736489509f. Paridade do bundle otimizado 1.1368683772161603e-13. A receita integral, os folds e os benchmarks estão em runs/etapa5a/finalistas.json.

## Instruções para a Etapa 5B

A decisão em runs/etapa5a/decisao-validacao.json contém hashes do estimador, manifesto, receita e limiar. O arquivo finalistas.json mantém os resultados de confirmação e os caminhos. Se disponível, a decisão da Etapa 4 permanece como fallback integral.

Execute a avaliação apenas depois de conferir o congelamento. O comando verifica hashes e usa as partições oficiais só para predição.

    cd /media/ssd/trabFinalIAM/PGAD
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv-2070/bin/python -m pgad.etapa5.release evaluate

Após a avaliação, gere os materiais em entrega-etapa5b.

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv-2070/bin/python -m pgad.etapa5.release materials

Na Etapa 5B, revise os rótulos de F1 e os textos sobre o corte do modelo. Verifique o notebook extraído, o PPTX, os filtros do dashboard e a atualização do guia com as métricas oficiais. Os artefatos das Etapas 3 e 4 ficam em seus caminhos originais.
