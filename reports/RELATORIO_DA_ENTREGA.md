# Entrega acadêmica de Aprendizado de Máquina

Matheus Covre de Queiroz e Pedro Dias Sartorio

## Resultado usado na defesa

A mistura por nível de vácuo da etapa 4, identificada como `mix-05`, obteve o menor RMSE entre os vencedores congelados avaliados no mesmo teste de CCPP. A solução de Occupancy é a da entrega original.

| CCPP · modelo | RMSE no teste (MW) ↓ | MAE no teste (MW) ↓ | R² no teste ↑ |
|---|---:|---:|---:|
| Random Forest publicada | 3,53760 | 2,52490 | 0,95742 |
| Etapa 4 · mistura selecionada | **2,75493** | **1,76117** | **0,97418** |
| Etapa 5B · comparação histórica | 2,75540 | 1,75202 | 0,97417 |
| Etapa 6 · comparação histórica | 2,75880 | 1,75234 | 0,97410 |

Na comparação com a floresta, o ganho foi de 0,78267 MW no RMSE, 0,76373 MW no MAE e 0,01676 no R². A redução relativa de RMSE foi 100 × (3,53760 − 2,75493) / 3,53760 = **22,12%**. O erro absoluto médio por leitura ficou em 1,76117 MW. A etapa 5B teve o menor MAE entre essas três misturas. A etapa 6 teve o menor RMSE nominal em validação, 2,61677 MW.

Cada rodada congelou sua escolha antes da avaliação correspondente. A comparação entre rodadas para esta entrega é retrospectiva. O teste de 1.906 linhas já era conhecido. Sua reutilização limita a interpretação do ganho como estimativa de desempenho futuro.

| Occupancy · modelo original | F1 interno | AUC interna | F1 no arquivo anterior | F1 no arquivo posterior |
|---|---:|---:|---:|---:|
| MLP | **0,98571** | 0,99932 | 0,92331 | 0,92151 |
| Logística | 0,96919 | 0,99212 | **0,97146** | **0,97933** |

A MLP teve precisão de 0,97458 e recall de 0,99711 no teste interno estratificado por leitura. As métricas de classificação da tabela original usam corte 0,50. O estudo de custo da MLP escolheu depois o corte 0,43 no próprio teste, atribuindo peso 3 ao falso negativo e 1 ao falso positivo. Os poucos dias de uma sala e a proximidade entre minutos do treino e do teste interno limitam a extrapolação. Os dois testes externos contêm 2.665 e 9.752 leituras.

## Engenharia, validação e limites

O Exact Vacuum isolado da etapa 3 usava uma tendência spline e a mistura de dois estimadores locais de resíduos, um geral e outro do grupo exato de V. Obteve 2,69001 MW em validação e 2,78055 MW no teste. A mistura selecionada desenvolve essa ideia. Seu primeiro membro tem peso de 85% e substitui o especialista do grupo por uma regressão com kernel. O segundo tem peso de 15% e estima resíduos com Ridge local sobre o treino inteiro.

Nos dois membros, a tendência spline e a escala são aprendidas somente no treino. O primeiro identifica grupos pela igualdade de V padronizado arredondado a oito casas. São necessárias três observações para formar um especialista. O kernel compara AT, AP e RH entre a consulta e todas as linhas desse grupo. A distância ao segundo vizinho regula a mistura do especialista com a base local geral. Observações de nível inédito ou escasso usam diretamente a base geral. A segunda Ridge aceita vizinhos em níveis distintos. A combinação final estima a potência em MW.

Na validação aleatória de cinco folds, a mistura obteve 2,62828 MW. Ao separar os níveis de V entre treino e validação o RMSE subiu para 4,59412 MW. No holdout aleatório havia especialista elegível para 1.873 das 1.906 consultas. A base tem uma única usina em plena carga e carece de ordem temporal confiável. A latência p95 observada foi 2,524 ms em 512 consultas individuais em uma thread de Xeon E5-2697 v3. O teste de inferência no computador de processo alvo permanece em aberto.

## Notebook autônomo

Abra o [notebook da entrega](../entregaFinal/IAM_DesafioFinal_Dupla_MatheusCovre_PedroSartorio/IAM_DesafioFinal.ipynb) no Google Colab e execute todas as células. A primeira célula de código instala as bibliotecas com `%pip`. O código carrega os ZIPs oficiais da UCI, verifica sua integridade e lê a planilha de CCPP e os três arquivos de Occupancy. Se os ZIPs originais estiverem na pasta `data/` ao lado do notebook, a carga usa os arquivos locais.

As definições da MLP e da LNN CfC, os hiperparâmetros selecionados na busca original e a receita `mix-05` estão no notebook. O reajuste calcula a extração de atributos, as divisões, as curvas de calibração do k-NN e as métricas. A validação agrupada aplica a atribuição histórica dos 625 níveis de V a cinco folds e refaz todas as previsões. A atribuição contém apenas identificadores de folds por nível, sem alvos ou previsões.

As métricas publicadas de Occupancy continuam registradas. Os resultados de um novo ajuste das redes e as medidas de latência variam com as bibliotecas e o hardware.

## Mapa da apresentação oral

A [versão anterior à revisão oral](../backups/Apresentacao_antes_da_revisao_oral.pptx) preserva os 31 slides de origem. A [cópia revisada](IAM_DesafioFinal_Apresentacao.pptx) usa a mesma identidade visual e exibe o bloco CCPP antes de Occupancy. Foram condensados os cartões de método, métricas, custos e encerramento. O slide 30 registra o hardware e as medições dos experimentos.

| Posições na cópia revisada | Conteúdo |
|---|---|
| 1–4 | Capa, método, síntese e sensores. |
| 5–8 | EDA comum, distribuições, qualidade, versões dos dados e ablações de síntese. |
| 9–18 | CCPP, da exploração dos sensores ao Exact Vacuum, à comparação final e ao diagnóstico de transferência. |
| 19–27 | Occupancy, da exploração dos sensores aos resultados originais, ROC, limiar e generalização. |
| 28–29 | Curvas de treino e arquitetura das redes originais. |
| 30–31 | Hardware medido, reprodução e limites da avaliação. |

Os slides 10, 11, 17, 18, 20, 21, 28 e 29 ficam disponíveis para a arguição e são pulados no modo de apresentação.

## Arquivos de entrega

- [Notebook para submissão](../entregaFinal/IAM_DesafioFinal_Dupla_MatheusCovre_PedroSartorio/IAM_DesafioFinal.ipynb).
- [Dados originais UCI](../entregaFinal/IAM_DesafioFinal_Dupla_MatheusCovre_PedroSartorio/data/) para execução local opcional.
- [PPTX para apresentação](IAM_DesafioFinal_Apresentacao.pptx).
- [Backups das versões anteriores](../backups/).
