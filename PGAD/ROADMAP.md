# Roadmap técnico e científico do estudo complementar

> Registro histórico da rodada. A seleção para apresentação e submissão consta no [relatório da entrega acadêmica](../reports/RELATORIO_DA_ENTREGA.md).

Matheus Covre de Queiroz e Pedro Dias Sartorio · Desafio Final de Introdução ao Aprendizado de Máquina

## Origem e escopo

O projeto original começou com aquisição e visualização das duas bases UCI. O README da raiz descreve essa fase. A versão de modelagem preservada na mesma raiz organiza preparação, busca com Optuna, ajuste, avaliação e rastreamento com Kedro/MLflow. Ela testa logística, Ridge, k-NN, Random Forest, SVM/SVR, MLP e Liquid Neural Network CfC, com PyTorch CUDA nas redes. As conclusões originais consultam holdouts e arquivos externos. Sua apresentação inclui fundação física, histórico de buscas, ROC, confusão, resíduos e trade-offs de hardware. Esses componentes orientam a defesa final.

No Occupancy, a MLP publicou F1 interno 0,98571 no split eestratificado por leitura. A logística publicou F1 0,97146 e 0,97933 nos arquivos UCI oficiais, liderando a transferência externa. No CCPP, Random Forest publicou RMSE 3,53760 MW, MAE 2,52490 MW e R² 0,95742. A latência original foi média por amostra em inferência em lote. O estudo complementar posterior mede p95 individual, com pré-processamento e hardware descritos.

- [README original](../README.md)
- [Código Kedro original](../src/desafio_final_iam/)
- [Apresentação original](../backups/Apresentacao_original_23_slides.pptx)
- [Métricas originais de Occupancy](../data/08_reporting/eixo_a_metrics.csv)
- [Métricas originais de CCPP](../data/08_reporting/eixo_b_metrics.csv)
- [Fontes, autores e hashes dos dados](../data/01_raw/fontes.json)
- [Roteiro acadêmico](../Roteiro_Desafio_Final_IAM.pdf)

## Problemas metodológicos e correções

| Situação inicial | Risco ou questão | Correção e evidência |
| --- | --- | --- |
| Split de Occupancy estratificado por leitura | Minutos vizinhos têm forte dependência. O teste aleatório mede interpolação sob mistura temporal | Blocos de 120 eestratificados por prevalência, purga a 30 leituras e folds progressivos. Datas fornecem ordem e reset de contexto apenas |
| Exposição histórica a testes | Estimativa de generalização deixa de ser nova quando o mesmo arquivo já orientou trabalho anterior | Decisões e hashes anteriores a cada avaliação posterior, registro explícito de exposição. Os testes atuais ficaram fora de ajuste e seleção |
| Amostras CCPP duplicadas e cinco planilhas embaralhadas | Um par duplicado pode atravessar a divisão. A ordem dos arquivos carece de significado temporal confiável | Uma aba, deduplicação de 41 linhas, teste 80/20 antes do ajuste e preservação da lista de holdout original |
| Escalonamento e geração sintética | Ajuste com todo o conjunto incluiria informação de validação | Escala e existência de vizinhos aprendidas no treino de cada fold. Geradores usam sensores e alvos apenas desse treino |
| Professor com prefixo monoclasse | No primeiro fold temporal, 65% do treino não continham presença | Avanço do corte interno até obter ambas as classes, embargo e trecho real futuro preservados. Smoke CUDA revalidou o corte. 470 checkpoints independentes do corte foram reutilizados |
| CV aleatória de CCPP favorece vizinhos de mesmo V | A métrica aleatória mede interpolação e pode mascarar extrapolação | Diagnóstico GroupKFold com valores de V disjuntos, sempre no desenvolvimento |
| Tamanho e velocidade originais em lote | O menor tempo médio em lote pode diferir do tempo de uma decisão de automação | CPU separada por processo, uma thread, pré-processamento, 512 leituras, p50/p95/p99, throughput e RSS |

O projeto original já implementava padronização em pipelines e deduplicação de CCPP antes da modelagem. A mudança de Occupancy parte da finalidade do split temporal, e não de uma afirmação de vazamento de rótulos no código original. O novo teste por blocos também reaproveita minutos historicamente vistos na investigação original.

## Hipótese inicial e infraestrutura

destilação adaptativa guiada por física nasceu da hipótese de que um aluno menor poderia transferir a qualidade de professores de boosting com menor custo de inferência. O ajuste combina perda supervisionada, rótulos suaves do comitê e reconstrução física auxiliar. A cabeça estima entalpia no Occupancy ou densidade no CCPP utilizando grandeza que já deriva dos sensores. Os professores são treinados em uma parte real interna e produzem os alvos suaves em outro trecho real, separado pelo embargo. A apresentação compara aluno proposto, aluno supervisionado, aluno sem perda física e comitê aprendido sobre todo o treino.

A infraestrutura tornou essa hipótese uma comparação entre famílias. As decisões podiam escolher um modelo que não use aluno, professores ou termos sintéticos. O estudo complementar designa o desenho experimental completo na entrega. Os modelos selecionados são as receitas com melhor evidência sob as regras declaradas para cada eixo.

Além das referências clássicas e MLP/CfC, a matriz inclui CatBoost, XGBoost, LightGBM, Extra Trees, k-NN, RBF e regressão aditiva. As famílias neurais investigadas incluem redes residuais, embeddings numéricos, TabM, TCN, GRU, misturas de especialistas, redes com spline e projeção local inspirada em NCA. A regressão adicional cobre kernel ridge denso, regressão local anisotrópica, especialistas por vácuo e métodos híbridos. As referências TabR e RealMLP orientaram desenho comparativo. O arquivo de cobertura registra as implementações efetivamente executadas.

O laboratório independente no estudo complementar usa CLI Python, perfis JSON, seeds 42/137/913, chave por receita e fold, manifesto de partição, SQLite, checkpoints NPZ atômicos e bundles CPU. As rotinas preservam IDs de linhas, hashes dos sensores e alvos e a identidade de cache. O suporte temporal usa histórico causal e reinicia em lacunas acima de 90 s, com padding pela primeira leitura disponível. A RTX 2070 Super de 8 GB foi validada com PyTorch 2.5.1+cu124. Pools CPU/CUDA, filas persistentes, poda e orçamento por trial permitiram retomada. Os benchmarks isolam uma leitura de CPU.

- [Handoff e validações iniciais](CONTINUAR_AMANHA.md)
- [Perfis e receitas](config/)
- [Partições](pgad/data.py) · [Atributos](pgad/features.py) · [Treino](pgad/experiment.py)
- [Implementação dos modelos e destilação](pgad/models.py)
- [Orquestração Optuna e filas](pgad/last/) · [Refinamento com OOF](pgad/etapa5/)
- [Testes automatizados](tests/)

## Dados e versões investigados

**Occupancy.** Cinco sensores crus e alvo binário. Foram avaliadas a visão instantânea, física, polinomial, transformação de sinais, contexto temporal e sequência. A visão física adiciona vapor, entalpia, luz × CO₂ e ponto de orvalho aproximado. A sequência causal cria níveis, taxas, média, desvio e variação da janela. A produção sintética por linha fica associada ao ramo instantâneo.

**CCPP.** Quatro sensores de processo e PE em MW. Atributos estudados incluem densidade do ar úmido, pressão parcial de vapor e ar seco, entalpia, temperatura em kelvin, interação AT × V e proxy AP/T. Cinética de Brayton e Rankine justifica a análise de temperatura e vácuo. As receitas finais usam a hipótese física para interpretar os dados e controlar grupos, com atributos numéricos especificados em cada receita.

| Gerador | Princípio | Limite experimental |
| --- | --- | --- |
| local e Mixup | Interpolar vizinhos ou pares. Classificação mistura dentro da classe. CCPP controla quartis de temperatura | Leva o modelo a regiões intermediárias e pode suavizar fronteiras importantes |
| ruído e deriva | Perturbar valores com escala do treino. Deriva desloca blocos contíguos de forma correlacionada | Perturbações simulam amplitudes plausíveis e preservam rótulos assumidos |
| light-domain | Reponderar iluminação e faixa de CO₂ no treino, com o alvo preservado | Teste de invariância projetado para sensores específicos. A distribuição real pode mudar de outra forma |
| SMOTE e hard | Interpolar a classe minoritária ou selecionar exemplos difíceis segundo piloto | Podem reforçar ruído de classificação. SMOTE aplica-se ao Occupancy |
| física e local+physics | Gerar em vizinhança e reconstruir razão de umidade ou interpolar potência sob restrição aproximada | A reconstrução usa relações aproximadas e dados de treino |
| cópula | Ajustar dependência e marginais empíricas | Reproduz associações aproximadas, com limites nos extremos |
| CTGAN, TVAE e difusão | Aprender localmente distribuições tabulares ou denoising a partir do treino | Maiores custos e sensibilidade. Smoke, cache e treino completo são evidências distintas |

Proporções típicas foram 0%, 10%, 25%, 50%, 100%, 200%, 500% e 1.000%. Houve doses dirigidas de 2,5% e 5% em etapas posteriores. Bancos de Etapa 4 amostram doses a partir de uma permutação reproduzível no treino do fold. As versões, sementes e hashes ficam sob datasets/. Nenhum peso externo foi usado. [Código dos geradores](pgad/synthetic.py) · [Cobertura por família e versão](EXPLORACAO_FINAL.md)

## Cronologia, mudanças e critérios

| Fase | Pergunta e execução | Resultado que orientou a fase seguinte |
| --- | --- | --- |
| Projeto original | EDA, referências lineares/árvores/redes, regimes externos e latência média | A logística liderou transferência em Occupancy. RF liderou holdout CCPP. Controles acadêmicos e prática de Optuna foram preservados |
| Etapa 1 | Testar partições, isolamento, síntese, CLI, correção de formas e custo. Smoke CPU 15 trials Occupancy e 12 CCPP | Prova de funcionamento e rastreabilidade. Os testes finais ficaram fechados |
| Etapa 2 base | TPE, redução sucessiva, modelos clássicos, MLP/CfC, destilação e alterações de representação | XGBoost de Occupancy F1 0,99140 em duas seeds e CCPP RMSE 3,13475 MW. A confirmação da síntese exigiu mais seeds |
| Etapa 2 refino | Ajustar famílias competitivas e ablações real/sintético, aluno/professor e físico/cru | Comitê XGB/CatBoost real F1 0,99088 em Occupancy e 3,05980 MW em CCPP. XGBoost Mixup caiu a 0,97997 em três seeds |
| Etapa 2 refino 2 | Reduzir árvores e confirmar modelos compactos no Occupancy | Comitê precedente manteve F1. XGBoost físico real de 48 árvores aproximou-se com F1 0,98968 |
| Etapa 3 | Regra causal de luz, XGBoost/ensambles e, em CCPP, regressão residual com métrica anisotrópica e vácuo | Occupancy F1 OOF a 0,5 0,99364. CCPP RMSE OOF 2,69001 e oficial 2,78055 MW. A queda nos UCI mostrou que F1 interno não explica tudo |
| Etapa 4 | Ampliar arquiteturas, matrizes de síntese, compressão e robustez. Confirmação temporal e agrupada | 14.099 conclusões, 5.496 podas, 1.044 adiamentos CUDA e seis falhas. CatBoost venceu o F1 ponderado interno. RMSE oficial CCPP caiu a 2,75493 MW |
| Etapa 5A | Retomar CUDA selecionada, reclassificar OOF por F1 nominal, novos modelos aditivos/logísticos e misturas locais | 13.314 conclusões, 118 CUDA anteriormente adiadas e 14.000 receitas primárias reindexadas. Comitê aditivo 0,99441 nominal 80/20 e CCPP 2,61875 MW OOF |
| Etapa 5B | Avaliar após seleção, exportar splines e montar entrega validada | Occupancy UCI 0,94856 / 0,90394. CCPP 2,75540 MW. Exportações equivalentes p95 mediano 0,726 / 0,926 ms |
| Etapa 6 | Priorizar robustez de Occupancy, combinações OOF, subconjuntos de sensores, refinamento local de CCPP, apresentação e organização | Ver a decisão e os resultados ao final deste documento |

Na Etapa 2 houve 322 trials completos e 82 podados. O ajuste do corte monoclasse foi feito antes da consolidação, preservando a tentativa anterior e o diagnóstico. Na Etapa 3, 490 propostas novas de Occupancy e 755 de CCPP complementaram as referências reaproveitadas. A combinação Occupancy 80% XGBoost temporal e 20% de regra de luz usou corte OOF de custo. Na Etapa 4, o melhor nominal interno e o melhor F1 ponderado não eram a mesma medida. A seleção fixou CatBoost com limiar 0,10 e um ramo XGBoost de peso zero, removível sem alterar saídas. A Etapa 5A voltou a maximizar F1 nominal por instrução, mantendo simulações como diagnóstico. A Etapa 6 combinou nominal, prequencial e estresse com piso nominal para considerar generalização.

- [Análise intermediária da Etapa 2](validation/etapa2-analise-intermediaria.md)
- [Artefatos e decisão da Etapa 3](runs/etapa3/) · [Relatório Etapa 3](reports/RESULTADOS.md)
- [Exploração integral da Etapa 4](EXPLORACAO_FINAL.md) · [Resultados da Etapa 4](entrega-etapa4/reports/RESULTADOS.md)
- [Consolidação da Etapa 5A](ETAPA5A_RESULTADOS.md)
- [Comparativo validado da Etapa 5B](entrega-etapa5b/reports/COMPARATIVO.md)

## Hipóteses, resultados negativos e evidência

| Hipótese | Evidência favorável | Resultado desfavorável ou limitação | Conclusão |
| --- | --- | --- | --- |
| Física derivada ajuda em todas as famílias | CatBoost de Occupancy ganhou mediana 0,02887 de F1 ponderado em dois pares Etapa 4. LightGBM CCPP ganhou 0,00901 MW em 90 pares | Aditivos de Occupancy perderam mediana 0,02608 em dois pares. Em CCPP, CatBoost perdeu 0,01362 MW em seis pares | Benefício dependente de família e protocolo |
| Síntese melhora generalização | Alguns pares com deriva, light-domain, ruído e síntese generativa melhoraram F1 ponderado | Mixup 10% pareceu ótimo em duas seeds e perdeu do real em três. CCPP local 25% teve redução mediana de −0,000905 MW em 53 pares | Efeito heterogêneo. Comparações isoladas e amostra limitada para alguns geradores |
| Destilação preserva o desempenho de professores | O aluno reduz dimensão de inferência e pode se beneficiar de rótulos suaves e perda física em controles específicos | Na Etapa 2, o aluno de Occupancy ficou em F1 0,94118 e CCPP em 4,12914 MW no refino, piores que os selecionados | Hipótese útil como método experimental. As melhores receitas responsáveis pelo resultado final têm outras estruturas |
| Estresse interno garante superioridade externa | A Etapa 4 melhorou ocupação nos blocos e reduziu FN em relação à Etapa 3 no oficial posterior | Nesse período, 597 FP com corte baixo e F1 0,82583. O comitê 5B melhorou F1 posterior, mantendo distância da logística original | A robustez simulada e desempenho oficial respondem perguntas distintas |
| Especialistas por vácuo melhoram previsão CCPP | RMSE aleatório melhorou da Etapa 3 à 5B, com maior ganho contra RF original | No teste por grupos disjuntos, RMSE aumenta aproximadamente a 4,6 MW. A proximidade em V contribui para interpolação | Especialistas são adequados no domínio medido, com transferência limitada |
| Redes complexas são indispensáveis | CfC e MLP forneceram referências fortes no original e ampliam a comparação técnica | Aditivos e correções locais atingiram melhores objetivos em validação sob os critérios escolhidos | Modelo é escolhido pela evidência e pelo custo de implantação |

## Critérios que descartaram alternativas

O ranking considerou comparações dentro do mesmo protocolo. Um trial podado usou uma regra de corte no desenvolvimento e não equivale a resultado inferior confirmado. Adiamento significa orçamento insuficiente. A Etapa 4 deixou 1.044 configurações CUDA na fila C ao atingir o prazo. A Etapa 5A recuperou 118. Nenhuma recuperada deslocou os finalistas 5A. Em todas as etapas foram mantidos modelos de referência e negativos úteis à interpretação. A Etapa 6 priorizou faixas próximas dos melhores OOF, diversos membros promissores e controles pareados. Comparou o mesmo incumbente sob seu protocolo novo antes da decisão.

Entre receitas próximas, o tamanho e p95 ajudam a escolher dentro de tolerâncias declaradas. Na Etapa 5A, 2,618753 MW OOF ficou 0,000465 MW acima do mínimo CCPP. O modelo adotado reduziu p95 de 1,063 para 0,956 ms e melhorou o erro agrupado em relação ao rival. A Etapa 4 manteve o menor RMSE histórico de holdout frente à 5B. Escolher pelo holdout posterior alteraria a integridade do protocolo.

## Otimização de inferência

Os experimentos separam a matemática da implantação e o critério de seleção. A remoção de um ramo com peso zero preservou a saída do CatBoost da Etapa 4. A fusão de padronização com coeficientes de logística reduz operações em variantes lineares. Em CCPP, o produto das bases spline pelos coeficientes ridge pode ser pré-combinado, e a escala dos sensores pode ser calculada uma vez para as duas correções. A Etapa 5B converteu tendências fundidas para polinômios locais avaliados pelo esquema de Horner. No Occupancy, calculou somente os atributos causais utilizados pelo ramo temporal. Foram verificadas diferenças nas ordens de 1e−16 em probabilidade e 1e−13 MW no CCPP, com classes idênticas. A Etapa 6 preserva as exportações equivalentes, conforme a receita de cada eixo.

## Limitações finais e hipóteses para novas investigações

O treino cobre poucos dias em uma sala e uma usina sob plena carga. Há exposição histórica a testes, sobreposição de treinos entre folds e dependência entre seeds nos mesmos registros. Nenhuma métrica prova causalidade física ou validade em prédios, regimes de potência ou plantas novos. A interpretação de vácuo agrupa níveis observados com poucas medições em alguns grupos. Variância de resíduos deve ser analisada por faixa de operação.

Para evidência externa, a próxima coleta deve ser inédita, incluir diferentes dias, iluminação, ventilação, ocupação, usinas e carga parcial. Recomendações de operação incluem registrar energia, conforto e falhas de sensor, avaliar histerese e limites de atuação no equipamento, medir processamento completo no alvo e validar um protocolo de atualização sem reutilizar o teste como desenvolvimento. Essas são propostas metodológicas, com resultados em aberto.

## Etapa 6 · confirmação e desfecho

A decisão de validação foi selada às 19:50:38 BRT. As partidas oficiais foram avaliadas depois do congelamento para as receitas novas. As receitas retidas preservam as medições históricas, com a mesma identidade de modelo.

A fila registrou 1530 conclusões, 2 adiamentos e 2 falhas. A triagem e confirmação usaram CPU e RTX 2070 Super. As misturas reaproveitaram previsões OOF.

A triagem de Occupancy começou com 31 subconjuntos não vazios de sensores e visões crua, não linear e temporal em três valores de C. A busca dirigida cruzou estimadores aditivos, logística L1/L2, características físicas e comparações real/sintético. Redes compactas e receitas CUDA adiadas participaram junto a candidatos já calibrados e OOF históricos. O refinamento selecionou vizinhanças de receitas usando apenas o desenvolvimento. O CCPP explorou Matérn 1/2 e 5/2 além do kernel prévio, variou métricas anisotrópicas, banda, número de vizinhos e penalizações spline/ridge. O kernel da família anterior permaneceu na combinação final.

| Eixo | Receita final | Validação principal | Validação adicional | p95 (ms) | Oficial |
| --- | --- | --- | --- | --- | --- |
| Occupancy | 9c4a994f5cdeebbb47 | 0,992665 | 0,990006 | 0,618 | 0,96087 / 0,89267 |
| CCPP | 551c8db484f02af3d6 | 2,616770 | 4,606623 | 0,858 | 2,75880 MW |

O comparativo apresenta o original, os resultados oficiais e os valores de desenvolvimento de cada etapa. O relatório completo separa F1 robusto e nominal, documenta as perdas em testes e reúne memória, tamanho, latência e paridade.

- [Tabela histórica](entrega-final/reports/COMPARATIVO.md)
- [Métricas, composição e seleção](entrega-final/reports/RESULTADOS.md)
- [Decisão selada](runs/etapa6/decisao-validacao.json)
- [Confirmações e benchmarks](runs/etapa6/consolidado.json)
- [Documentação de reprodução](entrega-final/REPRODUCAO.md)

O Occupancy trocou F1 nominal principal de 0,99494 para 0,99267 e elevou a nota robusta comparável de 0,97515 para 0,98597. No UCI posterior houve 214 → 3 FN e 176 → 489 FP. Os dois limiares correspondem a receitas distintas, e a decomposição é descritiva.
