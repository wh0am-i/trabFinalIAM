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

## Alterações no notebook

O notebook-base tinha 20 células. As nove células consecutivas da seção Occupancy, incluindo fontes, saídas, gráficos e contagens de execução, são as do arquivo original. O notebook mantém os controles acadêmicos, ablações físicas, históricos gráficos de calibração e diagnóstico dos regressores originais.

Foram inseridas dez células de explicação e implementação antes do diagnóstico final de CCPP. Elas ajustam os dois membros usando os quatro sensores reais, refazem a validação nominal e a agrupada, ajustam o vencedor nos 7.621 exemplos e conferem previsões, identificadores e alvos. A dispersão e os resíduos agora incluem a receita selecionada. O estudo de síntese integra a apresentação e o histórico de análise.

## Mapa da apresentação

A versão de trabalho partiu de uma duplicação integral da apresentação original de 23 slides. Os originais de referência continuam juntos na cópia de segurança, com seus textos, figuras, ordem e paginação anteriores. As mudanças de nomenclatura também alcançam os títulos impressos nos gráficos. Suas áreas de dados foram preservadas. A apresentação revisada tem **31 slides**, oito deles novos.

| Posições finais | Slides de origem, na ordem | Conteúdo |
|---|---|---|
| 1–4 | 1–4 | Capa, método, síntese e sensores. A síntese passa a citar o vencedor de CCPP. |
| 5 | Novo | Distribuições de CO₂ e potência, ausências, repetição e inspeção de umidade. |
| 6–10 | 5, 6, 14, 7, 15 | Correlações, dispersões e engenharia de atributos dos dois problemas. |
| 11–13 | Novos | Criação das versões, ablações com controles reais e proporções sintéticas efetivamente avaliadas. |
| 14–15 | 16, 17 | Calibração original de CCPP e tabela dos seis regressores de referência. |
| 16–19 | Novos | Exact Vacuum, mistura por nível, efeito em MW e diagnóstico de transferência. |
| 20–21 | 18, 19 | Dispersões originais e diagnóstico de resíduos da floresta. |
| 22–27 | 8–13 | Calibração, benchmark, ROC, confusão, limiar e generalização de Occupancy. |
| 28–29 | 20, 21 | Convergência e arquitetura das redes da entrega original. |
| 30–31 | 22, 23 | Recomendação de hardware e encerramento original sobre rastreabilidade, limitações e próximos passos. |

Os slides 7, 9, 10, 14, 20, 21, 28 e 29 ficam disponíveis para consulta na arguição e são pulados no modo de apresentação. A sequência oral tem 23 telas. Como divisão dos 15 minutos, a dupla pode dedicar 5 minutos à abertura e EDA, 5 ao CCPP e 5 a Occupancy e ao encerramento. O roteiro reserva mais 5 minutos para perguntas.

## Arquivos e reprodução

- Notebook executado em [notebooks/IAM_DesafioFinal.ipynb](../notebooks/IAM_DesafioFinal.ipynb).
- Apresentação em [reports/IAM_DesafioFinal_Apresentacao.pptx](IAM_DesafioFinal_Apresentacao.pptx).
- Dados UCI locais já convertidos em [data/02_intermediate](../data/02_intermediate/). Os quatro arquivos necessários acompanham o ZIP.
- Hiperparâmetros originais em [data/05_model_input](../data/05_model_input/). Os módulos de rede necessários acompanham o pacote em [src/desafio_final_iam](../src/desafio_final_iam/).
- Tabelas, previsões e atribuição histórica dos folds em [data/08_reporting](../data/08_reporting/). Cada linha dos arquivos de verificação é confrontada após o ajuste.
- Dependências em [requirements-notebook.txt](../requirements-notebook.txt).

Extraia o pacote mantendo as pastas, use Python 3.12 e instale as dependências com `python -m pip install -r requirements-notebook.txt`. Abra o notebook no Jupyter com o kernel desse ambiente e execute todas as células. O notebook usa CPU ou CUDA conforme o PyTorch disponível. Os números publicados de Occupancy correspondem à execução original em CUDA. Um reajuste das redes em outro hardware pode alterar as saídas, incluindo tempos. A reprodução do vencedor de CCPP funciona em CPU.

## Registros consultados e auditoria

O histórico de retomada, o roadmap, os relatórios das etapas 3 a 6 e as ablações pareadas documentam as receitas executadas. Na árvore dos experimentos, o arquivo `runs/etapa4/ccpp/confirmation/mix-05.json` fixa a composição selecionada. Os arquivos `selection.json`, `validation_robustness.json` e `final/metrics.json` da mesma rodada registram a decisão e seus resultados. O código de referência está nas classes `LocalLinear`, `ExactVacuumLocal`, `ResidualLocal` e `VacuumKernel`. A EDA distingue versões materializadas para ensaio de infraestrutura, execuções concluídas e controles pareados.

O notebook foi executado em kernel limpo a partir de uma extração do pacote. As 1.906 previsões de teste e as 7.621 previsões de validação por grupos coincidiram com os registros, com tolerância absoluta de 10⁻⁸ MW. A atribuição de folds foi conferida para impedir que um nível de V atravessasse treino e validação no controle agrupado. Os 31 slides foram renderizados, incluindo as telas de apoio. A cópia de segurança do projeto contém o notebook, o PPTX, o ZIP e os documentos anteriores à revisão.
