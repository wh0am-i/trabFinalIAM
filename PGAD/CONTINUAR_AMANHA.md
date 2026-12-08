# Continuar o estudo complementar na RTX 2070 Super

> Registro histórico da rodada. A seleção para apresentação e submissão consta no [relatório da entrega acadêmica](../reports/RELATORIO_DA_ENTREGA.md).

**Handoff para GPT‑6.2 Sol High · 3 de dezembro de 2026.** A RTX 2070 Super está validada. A execução anterior terminou a busca ampla nos dois eixos, um refinamento nos dois e um segundo refinamento curto de Occupancy. O estado atual é **validação concluída, testes oficiais fechados**. A retomada de 3/12 se limita a testes de infraestrutura, correções necessárias e documentação.

**Mantenha todo o desenvolvimento no estudo complementar. Não execute operações Git** de qualquer tipo. Trabalhe a partir desta pasta, use os dados locais já fornecidos e conserve a raiz, o histórico, o notebook, a apresentação e as configurações originais. Não baixe datasets ou pesos. A instalação das bibliotecas é a única etapa que precisa de acesso à rede.

## Estado para a próxima execução

Trate esta seção como o checkpoint atual. Os ensaios em CPU ao final do documento são o histórico da primeira etapa. Após os treinos da execução anterior, o disco contém cinco estudos de desenvolvimento completos, com `leaderboard.json`, confirmações por seed, benchmarks de CPU e `frozen.json` por estudo. Não há `runs/decisao-final.json`, testes finais ou referências em escala completa nesses estudos. O `frozen.json` local registra o vencedor do próprio estudo. A decisão global entre rodadas continua pendente. O notebook novo é um rascunho. O dashboard, o PPTX novo e o ZIP ainda dependem dos resultados congelados.

| Run e eixo | Trials completos / podados | Seeds | Melhor média OOF | Tempo de parede |
|---|---:|---|---|---:|
| `etapa2-base/occupancy` | 100 / 36 | 42, 137 | XGBoost · F1 0,99140 | 24,39 min após retomada + 8,88 min da tentativa inicial |
| `etapa2-base/ccpp` | 92 / 28 | 42, 137 | XGBoost · RMSE 3,13475 MW | 61,62 min |
| `etapa2-refino/occupancy` | 58 / 14 | 42, 137, 913 | XGBoost + CatBoost · F1 0,99088 | 11,11 min |
| `etapa2-refino/ccpp` | 52 / 4 | 42, 137, 913 | XGBoost + CatBoost · RMSE 3,05980 MW | 34,08 min |
| `etapa2-refino2/occupancy` | 20 / 0 | 42, 137, 913 | XGBoost + CatBoost · F1 0,99088 | 0,58 min |

São 322 trials completos e 82 podados. Tempos de refinamento incluem reaproveitamento exato de checkpoints, portanto descrevem o tempo da execução medida. Os cinco `frozen.json`, os hashes dos bundles e os manifestos foram conferidos com o código e o ambiente atuais. Os comandos de verificação e de retomada devem usar a `.venv-2070` de esta pasta.

### Resultados que orientam a retomada

- **Occupancy.** O Mixup de 10% no XGBoost físico obteve F1 0,99140 em duas seeds e 0,97997 em três, com 0,95709 na seed 913. O controle real teve 0,98872 nas três. O ensemble real polinomial XGBoost + CatBoost de `etapa2-refino2/occupancy` mantém F1 0,99088, DP 0,00061, limiar OOF 0,423244899, p95 preliminar de 2,390 ms e bundle de 137,9 KiB. Reproduziu o escore e o limiar do primeiro refinamento. No segundo refinamento, o XGBoost físico real de 48 árvores e profundidade 2 fez F1 0,98968, p95 de 1,078 ms e 53,0 KiB. É a alternativa compacta de validação. O aluno de destilação do primeiro refinamento ficou em F1 0,94118.
- **CCPP.** O ensemble real cru XGBoost + CatBoost de `etapa2-refino/ccpp`, com 650 árvores por membro e profundidade 8, obteve RMSE OOF 3,05980 MW, DP 0,00241, p95 preliminar de 2,117 ms e 8,73 MiB. Stacking com os mesmos membros fez 3,06566 MW. O XGBoost isolado cru ficou em 3,13475 MW. O aluno de destilação refinado ficou em 4,12914 MW. Para citar as ablações dos dois eixos, use `runs/etapa2-refino/<eixo>/confirmation/pgad.json`.
- **Proposta antes de abrir os testes.** Registrar `etapa2-refino2` para Occupancy e `etapa2-refino` para CCPP se o critério continuar sendo melhor média OOF confirmada em três seeds. O primeiro run conserva a receita e o limiar do ensemble de Occupancy e contém a comparação com o XGBoost de 48 árvores. O segundo contém o melhor RMSE confirmado de CCPP. Os valores de latência acima são dos rankings de desenvolvimento. O benchmark pareado final usa 512 leituras por modelo e mede também p50, p99, throughput e RSS.

As cinco buscas já concluídas fornecem controles clássicos e MLP, ablações, comparação de receitas reais/sintéticas e dois orçamentos de refinamento. O próximo passo, quando autorizado, é aproveitar esses artefatos e executar o fluxo de decisão, referências e avaliação mais abaixo. O perfil extreme permanece opcional para uma nova investigação baseada apenas em desenvolvimento.

### Correção e ambiente verificados

- O primeiro fold completo de Occupancy revelou que o corte nominal de 65% disponibilizava ao professor apenas a classe vazia. `pgad/models.py::teacher_split` agora avança o prefixo dentro do treino para obter as duas classes. O corte de regressão medido no primeiro fold usa 712 linhas para o professor, com 680 vazias e 32 ocupadas, 30 linhas de embargo e 181 reservadas. Stacking e o aluno destilado geraram as 952 previsões da validação desse fold em um ensaio CUDA. A tentativa original foi arquivada em `runs/etapa2-base-antes-corte/`. Foram recuperados 470 checkpoints das famílias sem dependência desse corte. Ver `validation/2070-migracao-checkpoints.log` e `validation/2070-primeiro-fold-pos-corte.log`.
- Python 3.12.8, PyTorch 2.5.1+cu124, driver NVIDIA 580.196.07, compute capability 7.5. As rodadas completas usaram FP32, batch 256, limite do alocador de 60%, zero workers de DataLoader e um treino CUDA por vez. O residente em GPU é limitado a 64 MiB de tensores de entrada e tem fallback em lotes de host. O AdamW CUDA usa a implementação fundida. O maior pico amostrado foi de **250 MiB para o processo** e **825 MiB para a placa**, em execuções distintas. A leitura a cada dois segundos inclui contexto do processo e, no total da placa, a interface gráfica. Ver `validation/2070-device.txt`, `validation/2070-kernel.log` e `validation/*-gpu.csv`.
- Na retomada de 3/12, `pip check` passou e o pytest registrou **92 aprovados, 2 pulados e 4 avisos**. O smoke CUDA pós-correção completou o aluno destilado, CfC e TabM nos dois eixos em 51,01 s e teve pico amostrado de 166 MiB do processo. A auditoria revalidou as configurações, partições, folds e hashes, além do SHA-256 e da lista de arquivos originais da raiz. Nenhum treino intensivo foi iniciado nesta retomada. Ver `validation/2070-pip-check-handoff.log`, `validation/2070-suite-handoff.log`, `validation/2070-smoke-handoff-execution.json` e `validation/2070-integridade-handoff.log`.
- `reusar_folds.py` valida código, dependências, partições e configuração de ajuste e estresse antes de copiar checkpoints para refinamento. A chave da previsão continua sendo receita completa, seed e fold. `comparar_final.py` registra a decisão global e avalia no mesmo protocolo o congelado e os vencedores históricos reajustados, MLP e RF. `gerar_materiais.py` gera os materiais do projeto a partir dos artefatos medidos. O preflight em kernel limpo reproduziu EDA, splits, controles físicos e os seis controles acadêmicos de k-NN, RF e MLP nos dois eixos. O preflight de referências verificou serialização e recarga com fixtures do desenvolvimento. Ver `validation/2070-notebook-preflight.log` e `validation/2070-referencia-final-preflight.log`.

## Entrega acadêmica

Leia `../Roteiro_Desafio_Final_IAM.pdf` por inteiro, em particular as seções 3 a 6. A dupla trabalha nos dois eixos. Occupancy classifica a presença para controle HVAC e de iluminação. CCPP estima potência elétrica líquida em MW a plena carga a partir de quatro sensores. O notebook executável com saídas precisa conter, para cada eixo:

1. Contexto mecatrônico, sensores, unidades e alvo.
2. EDA de desenvolvimento com estatísticas, correlação de Pearson, dispersões e interpretação física das observações.
3. Divisão protegida e estratificação na classificação, com ajuste dos escaladores exclusivamente no treino.
4. Variável física derivada e comparação numérica pareada com os sensores originais.
5. Pelo menos três clássicos e uma MLP. Manter `linear`, `knn`, `rf` e `skmlp` na rodada acadêmica. Esta última usa as classes MLP do scikit-learn citadas no roteiro.
6. CV e calibração gráfica dos hiperparâmetros.
7. Avaliação multimétrica, custos FP/FN, ROC, confusão normalizada, R², MAE/RMSE em MW, real versus predito com reta de 45°, diagnóstico dos resíduos e recomendação industrial fundamentada em medições.

O roteiro dá 1,5 ponto para EDA/pré-processamento, 1 para engenharia de atributos, 2,5 para modelagem/otimização/MLP, 3 para avaliação e 2 para apresentação. São 15 minutos de exposição divididos entre os dois alunos e 5 para arguição. O prazo indicado no PDF é 08/12 às 15h30. A entrega no SIGAA é um ZIP no padrão `IAM_DesafioFinal_Dupla_NomeAluno1_NomeAluno2.zip` com notebook executado e slides.

## Auditoria do projeto original

- O README retrata a etapa inicial. A implementação está em `../src/desafio_final_iam/`. O registro Kedro combina os eixos e expõe preparação, busca e treino. O catálogo lê os quatro CSVs intermediários e grava parâmetros e resultados em diretórios numerados. O script de execução e o tracking MLflow apontam para caminhos pessoais do autor. O estudo complementar tem CLI independente e usa SQLite do Optuna, JSON, NPZ e CSV locais.
- O original ajusta StandardScaler/RobustScaler dentro de pipelines por fold. Usa TPE e MedianPruner, seed 42, orçamento de 40/25/20 trials por família e 40/80 épocas para busca/treino neural. As redes em `lnn_models.py` incluem MLP e CfC. O CfC original recebe sequência de comprimento um. Os CSVs e JSONs publicados estão em `../data/08_reporting/` e os hiperparâmetros em `../data/05_model_input/`.
- Em Occupancy, o original dividiu minutos vizinhos aleatoriamente com estratificação e CV embaralhada. O vencedor foi ordenado por F1 de teste e o limiar de custo foi escolhido sobre esse mesmo teste. O resumo publica MLP com F1 interno 0,98571 e limiar 0,43. A tabela também divulga F1 de 0,92331 e 0,92151 para a MLP nos arquivos externos. Estes números têm protocolos diferentes.
- Em CCPP, o original já selecionava a primeira aba e removia 41 duplicatas completas antes da divisão. A EDA dos nós via também o futuro holdout, e a tabela ordenava modelos pelo RMSE de teste. Publicou RF com MAE 2,5249 e RMSE 3,5376 MW. O benchmark histórico dividia o tempo de um lote pelo número de linhas. As latências individuais precisam ser medidas novamente.
- O notebook original tem 20 células com as duas análises. O gerador reproduz a seleção no teste e há conclusões escritas à mão. O PPTX tem 23 slides. `gerar_apresentacao.py` combina figuras, textos fixos e valores dos resumos. `gerar_graficos_extra.py` refaz treinos e splits antigos. `visualizar_dados.py` pode baixar dados e sobrescrever intermediários e `gerar_dashboard.py` embute os dados em HTML. O ZIP original só contém notebook e slides.
- **Os testes originais já foram consultados.** O novo procedimento protege as decisões daqui em diante. O holdout CCPP reproduz a divisão histórica, e os arquivos oficiais de Occupancy também já foram publicados. Parte dos exemplos do atual holdout por blocos participou da pesquisa original. A estimativa final deve registrar essa exposição histórica. `references` refaz os seis modelos publicados de cada eixo nos folds do estudo complementar, com os parâmetros arquivados e os atributos originais. As referências históricas ficam fora da busca de vencedores.

## Partições e causalidade

| Eixo | Desenvolvimento | Avaliação final |
|---|---|---|
| Occupancy | Os 8.143 registros de `datatraining.csv` são agrupados em blocos de 120 minutos e estratificados por proporção de presença. Reservam-se cerca de 20% dos blocos com seed 42. Uma margem de pelo menos 30 observações em torno do holdout deixa 5.713 linhas de desenvolvimento com configuração padrão. CV progressiva de cinco folds, treino anterior e intervalo de exclusão. | Blocos acadêmicos reservados, `datatest.csv` (2.665 registros, coletados **antes** do treino) e `datatest2.csv` (9.752, **depois**). Cada partição recebe seu próprio resultado. |
| CCPP | Primeira aba de 9.568 linhas. O teste automatizado compara as cinco como multiconjuntos e a primeira com o CSV. Restam 9.527 linhas únicas e 7.621 de treino. A implementação verifica repetições de sensores com alvos conflitantes e usa KFold embaralhado fixo no desenvolvimento. | 1.906 linhas isoladas pela mesma divisão 80/20, seed 42, do pipeline original após deduplicação. A planilha embaralhada não oferece cronologia para validar extrapolação no tempo. |

A estratificação de Occupancy opera sobre **blocos**, preservando a estrutura local. Um fold de validação padrão contém só a classe vazia. As métricas de seleção usam as previsões fora do fold reunidas, inclusive nesse período, para contar falsos positivos. Há cinco lotes de 952 minutos de validação. Cada fold recalcula seus atributos, estatísticas, modelos e sintetizadores. O maior comprimento configurado de janela aumenta automaticamente a margem quando necessário. Uma janela começa de novo em cada partição e após lacunas maiores que 90 s. Ausência de história é tratada repetindo a primeira leitura disponível. Para inferência online, mantenha o histórico bruto limitado à janela e use `bundle.decide(historico, last_only=True)` em classificação.

## Arquitetura e arquivos

| Caminho no estudo complementar | Responsabilidade |
|---|---|
| `pgad/data.py`, `features.py` | Fontes, splits, identificação por linha e atributos instantâneos/causais. |
| `pgad/synthetic.py`, `laboratorio.py` | Geradores em espaço de sensores, cache por partição e materialização opcional de versões. |
| `pgad/models.py`, `neural.py`, `references.py` | Candidatos individuais, comitês, aluno e reexecução dos clássicos/MLP/CfC originais. |
| `pgad/config.py`, `config/*.json` | Orçamentos, escolhas condicionais da busca e propostas explícitas. |
| `pgad/experiment.py`, `io.py`, `__main__.py` | Optuna, checkpoints, confirmação, congelamento, avaliação final e escrita atômica. |
| `pgad/evaluate.py`, `bench_worker.py`, `report.py` | Métricas, perturbações, benchmark em processo novo e gráficos. |
| `refinar.py` | Gera uma configuração nova a partir de finalistas de validação de rodadas compatíveis. |
| `tests/`, `validation/` | Testes, logs do ensaio, versões de dependências e evidências. |
| `datasets/`, `runs/<id>/<eixo>/` | Cache sintético, receitas, estudos, previsões por fold, modelos CPU e relatórios. |

**Atributos.** Além de sensores crus, há termos polinomiais, logaritmos com sinal e variáveis psicrométricas. Occupancy usa aproximação de pressão de vapor, entalpia específica a partir de HumidityRatio, ponto de orvalho aproximado e interação luz–CO₂. A visão temporal acrescenta taxas por minuto, médias, desvios e variação da janela de cada sensor. O CfC e a GRU recebem tensores reais de janelas. CCPP converte AT para K e AP de mbar para Pa, estima pressão parcial seca e de vapor, densidade do ar úmido por gases ideais, entalpia em kJ/kg de ar seco e interações com V. O vácuo do condensador permanece em cm Hg. Nenhum balanço completo da usina é identificável a partir desses sensores. O candidato LightGBM com temperatura monotonicamente decrescente é uma hipótese opcional somente na visão crua de CCPP. [Equações e unidades de referência da PsychroLib](https://psychrometrics.github.io/psychrolib/api_docs.html)

**Versões de dados.** O laboratório oferece `noise` com covariância do treino, `local` com vizinhos padronizados, `smote` com interpolação uniforme entre vizinhos da classe minoritária, `mixup` de pares (mesma classe em Occupancy, mesmo quartil de temperatura de treino em CCPP), `hard` com ponderação pelo erro out-of-bag de um piloto, `copula` gaussiana com marginais empíricas, `ctgan`, `tvae`, `diffusion` com denoising e amostragem reversa, e `physics`. Este último interpola vizinhos e reconstrói a razão de umidade por pressão local inferida ou interpola PE pela densidade local. As relações de potência sintéticas são aproximações supervisionadas. Nos geradores aprendidos, Occupancy usa modelos condicionados por classe e CCPP modela conjuntamente sensores e PE. Todos os pesos partem de inicialização local. `local+physics` divide a cota entre métodos. Os multiplicadores 0, 0.1, 0.25, 0.5, 1, 2, 5 e 10 correspondem a 0% até 1.000%. Outros valores não negativos são permitidos. O cache inclui hash dos valores, alvos, ordem/índices de treino, parâmetros, código, dependências e seed. As visões temporais usam somente sequências reais, pois os geradores de linhas independentes não fornecem uma trajetória.

**Modelos.** A configuração aceita `linear`, `knn`, `rf`, `svm`, `skmlp`, `extra`, `cat`, `lgbm`, `xgb`, `mlp`, `residual`, `tabm`, `rbf`, `kan`, `lnn`, `gru`, `hybrid`, `moe`, `ensemble`, `stack` e `estudo complementar`. TabM usa a implementação dos autores. A KAN usa splines lineares treináveis por conexão. Os especialistas processam subconjuntos físicos de sensores com porta aprendida sobre o regime. O híbrido CCPP ajusta uma tendência ridge semiempírica e aprende seu resíduo. GRU é exclusiva de Occupancy. CfC em CCPP opera em um passo. As famílias com sufixo `-temporal` competem com estatísticas de janelas e ficam identificadas na tabela. [Implementação TabM](https://github.com/yandex-research/tabm)

**Ensemble, stacking e estudo complementar.** O comitê combina previsões de professores por média. Stacking aprende pesos não negativos em uma partição interna reservada e reajusta os membros no treino disponível. Para destilação, os professores aprendem na parte interna de ajuste e produzem alvos suaves na parte interna reservada. A reserva nominal é de 35%. Em Occupancy a divisão é temporal, tem embargo e pode deslocar o corte para garantir ambas as classes no prefixo de ajuste. O aluno aprende com todos os rótulos de treino, incluindo os sintéticos quando configurados. A perda suave só usa linhas reais reservadas que ficaram fora do ajuste do professor. Uma cabeça auxiliar reconstrói entalpia em Occupancy ou densidade em CCPP, padronizadas pelo treino. A função objetivo é perda supervisionada + peso de destilação × perda suave + peso físico × erro quadrático auxiliar. Há BCE/focal ou MSE/Huber conforme a tarefa. A saída é probabilidade ou MW. O arquivo de implantação do aluno dispensa os professores. As ablações medem o efeito dos rótulos suaves, da supervisão física, dos atributos e da síntese.

## Ambiente e orçamento

Trabalhe a partir de `PGAD/`. Use a `.venv-2070` validada nesta máquina. Se for necessário reinstalar o ambiente, use Python 3.12, a wheel CUDA 12.4 e os mesmos pins. No Windows, o executável da venv fica em `.venv-2070/Scripts/python.exe`. [Distribuições oficiais PyTorch](https://pytorch.org/get-started/previous-versions/)

```bash
# Somente para reconstruir a venv em outra máquina.
python3.12 -m venv .venv-2070
source .venv-2070/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt nbclient ipykernel nbformat python-pptx
```

```bash
source .venv-2070/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/.mpl"
python -m pip check
nvidia-smi
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(), torch.cuda.get_device_capability(), torch.version.cuda); x=torch.ones(8,8,device="cuda"); print((x@x).sum().item())'
python -m pytest -q
python medir_execucao.py 2070-smoke-repro develop --profile smoke --config config/check-gpu.json --run smoke-2070-repro
```

O smoke usa subconjuntos, dois folds e uma época. A busca completa em `config/etapa2-base.json` usa cinco folds, oito trials por família, duas seeds de confirmação, até 45 épocas nas propostas amostradas, 192 árvores como padrão e propostas explícitas maiores. Os refinamentos confirmam as receitas nas seeds 42, 137 e 913. As árvores e todos os benchmarks de implantação usam CPU.

## Reprodução das rodadas já concluídas

A tabela do checkpoint associa resultados aos seus IDs. A configuração da busca ampla é `config/etapa2-base.json`. Os refinamentos usam `config/etapa2-refino-occupancy.json`, `config/etapa2-refino-ccpp.json` e `config/etapa2-refino2-occupancy.json`. Os comandos exatos estão em `README.md`. Só reexecute busca ampla se houver motivo experimental e em ID próprio quando código, configuração, dados ou dependências mudarem. `medir_execucao.py` registra tempo de parede, logs e telemetria de VRAM. Preserve os logs já medidos usando outro rótulo para a reprodução.

`laboratorio.py` continua disponível para exportar versões por fold. Para CCPP, uma receita local de exemplo é `local+physics`, visão física e proporção 0,25. Cada export usa somente o treino do fold. Os caches sintéticos de `datasets/` têm receitas e hashes. Evite materializar versões adicionais sem finalidade experimental.

`config/2070-extreme.json` permanece uma opção de exploração em uma rodada posterior. O perfil extreme prevê 60 trials por família, até 120 épocas e 512 árvores como padrão de busca. O valor `seconds=21600` limita cada invocação de busca por eixo e só é verificado entre trials. A confirmação pode levar tempo adicional. Use um eixo por vez e outro ID. O perfil `unrestricted` aceita configurações locais de modelos, professores, geradores, razões, janelas, sementes, folds, custos e orçamento.

As execuções guardam SQLite, proposta por trial e NPZ atômico por receita, seed e fold. Retomar com o mesmo ID exige manifesto compatível. Folds já completos são reaproveitados e um fold interrompido volta a rodar desde o início. O lock mantém um escritor por eixo e run. `reusar_folds.py` transfere checkpoints compatíveis entre rodadas e preserva a chave exata da receita.

## Como interpretar e refinar

1. Abrir `runs/<id>/<eixo>/leaderboard.json` e `confirmation/<familia>.json`. A seleção primária maximiza F1 fora do fold ao limiar fixo de 0,5 ou minimiza RMSE em MW. `selection_loss` é **−F1** ou **RMSE**, portanto menor é melhor. A confirmação usa média e desvio entre seeds em folds idênticos. A primeira seed foi pré-definida para o bundle implantável. Mais seeds avaliam variabilidade de treino e síntese; elas não criam novas séries ou novas usinas.
2. Conferir controles pareados e o melhor trial real. Um vencedor sintético retorna ao controle sem síntese se a média confirmada do controle for pelo menos igual. Ganhos marginais devem ser confrontados com variação por seed/fold, custo e estabilidade. Em `confirmation/pgad.json`, comparar `student_only`, `no_physics_loss` e `teacher_only`, além das famílias independentes e do ensemble não destilado. Não declarar superioridade do estudo complementar sem essa comparação.
3. Para Occupancy, ler F1, precision, recall, ROC-AUC, PR-AUC trapezoidal, average precision, FP/FN e custo por linha. O limiar operacional minimiza custo de validação entre todos os escores distintos. O padrão atribui peso 1 a FP e 3 a FN, como no projeto original. Os indicadores OOF no limiar escolhido são de calibração; o teste congelado fornece a estimativa posterior. Atraso mediano em segundos para entrada e saída acompanha contagens de transições detectadas/perdidas. Para CCPP, inspecionar MAE, RMSE, R², viés e dispersão de resíduos por decil de predição. `noise` e `drift` usam a escala dos sensores do treino, com amplitude configurável. São cenários de estresse simulados.
4. Comparar `latency_p50_ms`, `latency_p95_ms`, `latency_p99_ms`, `throughput_rows_s`, tamanho do pickle e RSS. Cada modelo é recarregado em processo CPU novo, com uma thread de inferência, aquecimento e a mesma amostragem. Uma medição individual processa sensores brutos, histórico causal quando aplicável, atributos, scaler, modelo e decisão atual. Throughput usa lote de até 256. O RSS é amostrado a cada 5 ms e inclui bibliotecas e runtime. O delta de carga é medido desde antes da desserialização. Medir também no computador de processo a ser usado antes de fazer afirmações sobre implantação. O código Python/PyTorch não foi portado para Cortex-M ou CLP.
5. `pareto=true` indica modelos não dominados em perda de seleção, p95 e bytes. `max_p95_ms` e `max_model_bytes` podem ser especificados **antes** do treino para elegibilidade. Entre elegíveis, vence a melhor média de validação. Empates usam p95 e tamanho. Nenhuma tolerância industrial foi inventada para o perfil padrão.

**Refinamento futuro.** Os refinamentos previstos para esta rodada já ocorreram. Para uma nova rodada autorizada, `refinar.py` lê somente manifestos, rankings e confirmações OOF. Preserve o conjunto de folds e as seeds quando quiser comparação direta. Um comprimento de janela que aumente o embargo define outro protocolo. Mantenha o controle real quando testar síntese e faça comparações pareadas antes de atribuir um ganho ao gerador ou à física.

## Decisão, referências e avaliação final pendentes

Execute somente quando a próxima rodada de trabalho autorizar essa etapa. Primeiro confira os rankings e decida os dois runs usando somente a validação. O exemplo abaixo usa os candidatos propostos no checkpoint. `seal` registra a decisão global e os hashes em `runs/decisao-final.json`. Ele valida os bundles e recusa sobrescrever uma decisão anterior.

```bash
source .venv-2070/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/.mpl"

python comparar_final.py seal --occupancy etapa2-refino2 --ccpp etapa2-refino \
  --rationale "Em cinco folds e três seeds, o ensemble real confirmou F1 OOF 0,99088 em Occupancy e RMSE OOF 3,05980 MW em CCPP. O segundo refinamento de Occupancy preservou a receita e o limiar OOF."

python medir_execucao.py etapa2-referencias-occupancy references --task occupancy \
  --profile unrestricted --config config/etapa2-refino2-occupancy.json --run etapa2-refino2
python medir_execucao.py etapa2-referencias-ccpp references --task ccpp \
  --profile unrestricted --config config/etapa2-refino-ccpp.json --run etapa2-refino
python comparar_final.py evaluate
```

O comando `references` reexecuta as seis configurações arquivadas por eixo nos folds atuais, com 80 épocas nas redes originais. Execute os eixos em sequência. O avaliador confirma a decisão registrada, usa os testes apenas para obter métricas, compara com MLP e RF históricos reestimados no desenvolvimento e roda um benchmark de CPU pareado. O corte da MLP histórica também vem de OOF.

Consultar `final/metrics.json`, `final/deployment_benchmark.json`, `final_baseline/metrics.json`, os CSVs de predição e os gráficos em `report/`. Conservar resultados adversos e os IDs dos runs no texto. Os testes oficiais ficam fora de qualquer novo ajuste ou escolha de modelo.

## Materiais acadêmicos após a avaliação

A implementação está em `materiais/` e `gerar_materiais.py`. O build espera a decisão global, métricas dos congelados e baselines, e benchmarks pareados. Até lá, o arquivo em `notebooks/` é uma versão de trabalho. Os controles acadêmicos já foram reexecutados em preflight, mas o notebook integral e a submissão dependem dos resultados finais.

```bash
python gerar_materiais.py build
python gerar_materiais.py execute
```

- Conferir as sete seções do roteiro, gráficos, tabelas, resultados adversos e a distinção entre validação, teste congelado e legado. O notebook usa os recursos locais relativos e reexecuta os clássicos e a MLP em CPU.
- Abrir `reports/dashboard.html` no navegador e trocar eixo, rodada, família e regime. Verificar tabelas, figuras e exportação CSV local.
- Renderizar os 23 slides de `reports/IAM_DesafioFinal_Apresentacao_PGAD.pptx` e verificar números, unidades, títulos e cortes. O gerador parte do PPTX original, reutiliza sua identidade visual e conserva os autores. As notas dividem 15 minutos de exposição, seguidos de arguição. Há LibreOffice local de verificação em `validation/.office/root/usr/lib/libreoffice/program/soffice.bin` com bibliotecas sob `validation/.office/root/usr/lib`. O renderizador já abriu o PPTX original. A saída final ainda precisa dessa conferência.
- Depois da revisão, rodar `python gerar_materiais.py zip`. Extrair `IAM_DesafioFinal_Dupla_MatheusCovre_PedroSartorio.zip` em um diretório de validação sob estudo complementar. Reexecutar o notebook extraído com `python gerar_materiais.py execute --notebook <caminho-do-notebook-extraído>`. O ambiente Python fornece as bibliotecas e os recursos da entrega vêm da extração. O pacote deve conter notebook com saídas, PPTX e recursos relativos, sem venv, caches, SQLite ou artefatos de smoke.

## O que falta medir

- O ambiente e os experimentos do checkpoint acima estão verificados. Faltam as referências completas no protocolo complementar, a avaliação oficial dos congelados e o benchmark pareado com os vencedores históricos. Uma nova busca intensiva depende de escopo e de uma hipótese nova de validação.
- A medição em CPU começa com o processo aquecido e um buffer de leituras brutas disponível. O tamanho se refere ao bundle serializado; bibliotecas de inferência e sistema operacional entram no RSS. Para selecionar hardware, medir também latência da leitura do sensor, inicialização e toda a cadeia de controle no alvo.
- O pós-processamento de eventos conta uma transição como perdida se o estado mudar de novo ou o trecho acabar antes da primeira detecção correta. Comparar atrasos junto com essa contagem. Os poucos dias de Occupancy limitam a precisão de inferências sobre sazonalidade e drift real. O histórico do CCPP carece de tempo, vazão, combustível e carga parcial. As fórmulas auxiliares fornecem supervisão física sobre os sensores e a sua utilidade precisa passar pela ablação.
- Os folds usados para busca e confirmação são os mesmos. As médias de validação sofreram seleção e o desvio entre seeds não é intervalo de confiança de generalização. Manter o teste fechado até a decisão final e declarar a consulta histórica. A preparação do notebook, dashboard, apresentação e pacote do SIGAA com resultados definitivos cabe à próxima etapa.

## Histórico da validação em CPU anterior às rodadas da RTX

| Verificação executada em CPU | Resultado observado |
|---|---|
| Imports, compilação, dependências | Importação real de Torch, ncps/CfC, TabM, CTGAN/TVAE, CatBoost, LightGBM, XGBoost e Optuna. `pip check` sem dependências quebradas. |
| Suíte automatizada | **91 testes passaram, 2 combinações específicas do outro eixo foram puladas** (GRU em CCPP e híbrido de regressão em Occupancy). Quatro avisos de convergência em uma época ou depreciação de SciPy/sklearn. Ver `validation/suite-final.log`. |
| Dados e geradores | Hashes SHA-256 dos ZIPs iguais aos valores já arquivados, primeira aba igual ao CSV e equivalência das cinco abas verificada. Todos os geradores aplicáveis foram ajustados e amostrados. Testados percentuais até 1.000%, ratio personalizado, combinação de métodos, cache e mudança de partição. Um export CCPP com 240 linhas reais e 60 sintéticas gerou matriz 300 × 11. Ver `validation/origens.json` e `validation/versao-final.log`. |
| Modelos e causalidade | Treino, predição, serialização e recarga em todos os pares modelo/eixo aplicáveis. Invariância de prefixo, reinício após lacuna, saída individual igual à previsão em sequência e exclusão temporal foram verificadas. |
| Recuperação e decisão | Interrupção deliberada após o primeiro fold. A retomada preservou o checkpoint anterior e o número planejado de trials. Poda exercitada com Successive Halving e treino real. Congelamento, idempotência, hash do bundle e aplicação do limiar fixo verificados com fixtures de desenvolvimento nos dois eixos. Corrigido e testado o arredondamento do limiar acima de 1 para probabilidades float32. |
| Protocolo com dados completos | Apenas uma regressão logística temporal e uma ridge física, em cinco folds reais, para verificar os tamanhos e o fold monoclasse. F1 OOF ao limiar 0,5 de **0,90628** em 4.760 minutos, RMSE OOF de **4,33501 MW** em 7.621 observações. São verificações de baselines fixos, fora da seleção definitiva. Ver `validation/linear-five-fold/summary.json`. |
| CLI e artefatos | O smoke completou 15 trials em cinco famílias de Occupancy e 12 em quatro famílias de CCPP. Conferidos os nove bundles, os hashes dos vencedores, as tabelas e os 11 gráficos. Nenhum dos dois eixos gerou avaliação de teste final. Ver `validation/integridade.json` e `validation/smoke-final.log`. |
| Referências históricas | Seis configurações arquivadas por eixo reexecutadas em escala smoke. Tabelas `runs/smoke-validado/{occupancy,ccpp}/references/comparison.csv`. |
| Isolamento | O primeiro pytest descobriu a configuração da raiz. Seu cache temporário foi movido para estudo complementar e `pytest.ini` agora fixa o diretório local. Os arquivos originais permanecem preservados. |

O ensaio histórico pode ser reproduzido a partir do estudo complementar em uma venv com a wheel CPU. Use novo ID com o código atual. As previsões do teste acadêmico e dos arquivos oficiais ficaram fora desse ensaio.

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m pgad develop --profile smoke --config config/check-search.json --run smoke-cpu-repro
.venv/bin/python -m pgad references --profile smoke --config config/check-search.json --run smoke-cpu-repro
```
