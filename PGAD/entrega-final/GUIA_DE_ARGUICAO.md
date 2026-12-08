# Guia de arguição · 5 minutos

> Registro histórico da rodada. A seleção para apresentação e submissão consta no [relatório da entrega acadêmica](../../reports/RELATORIO_DA_ENTREGA.md).

Comece pela partição e pela métrica. Em seguida, explique o motivo do resultado e uma limitação relevante. Use os slides de apoio para tabelas e matrizes completas.

| Pergunta provável | Resposta técnica |
| --- | --- |
| Superaram o projeto original? | Em CCPP, 2,75880 MW ante 3,53760 MW no mesmo holdout. Em Occupancy, cite a comparação por período: 0,96087 e 0,89267 ante 0,97146 e 0,97933 da logística publicada. |
| Por que preservar ou trocar o candidato 5B? | Confirmamos pelo mesmo protocolo e aplicamos piso nominal, transferência e elegibilidade em p95. Os valores oficiais mediram a decisão já congelada. |
| Uma AUC alta resolve a operação? | No UCI posterior, AUC 0,99574 e 3 FN no mesmo modelo. AUC avalia a ordenação sobre vários limiares. A automação usa um ponto de operação. |
| Por que evitar split por minuto? | Minutos vizinhos compartilham estado e grandezas. Os blocos preservam a dependência e o embargo protege fronteiras. Separar por leitura tende a tornar a tarefa de interpolar mais fácil. |
| E se a sala sempre receber luz natural? | Mude o protocolo de avaliação usando novos períodos rotulados. Analise luz, CO₂ e transições. O estresse atual é uma simulação, e a distribuição muda entre os períodos reais. |
| Como saber se a síntese ajudou? | Use pares com receita, seed e folds idênticos. A comparação pública mostra ganhos e perdas dependendo da família e do gerador. Um vencedor com síntese não estabelece causalidade isoladamente. |
| Por que destilação deu nome ao projeto? | Foi a hipótese inicial. O laboratório comparou aluno, professores e aprendizes supervisionados. O modelo entregue é a receita ganhadora da comparação, que pode pertencer a outra família. |
| Como é o kernel de Matérn e por que agrupar por V? | O kernel atribui pesos semelhantes a pontos próximos no mesmo nível de V. Um especialista aprende resíduo em torno de uma média de grupo. V ausente aciona a regra local geral. |
| Por que o CCPP usa RMSE em vez de MAE? | O RMSE pesa mais erros grandes de potência. MAE mostra o erro típico em MW, e R² mede fração explicada da variância. As três métricas aparecem juntas. |
| Como aferiram homocedasticidade? | O gráfico mostra resíduos por potência predita, média e DP por decil. Variação na dispersão pode sugerir heterocedasticidade. Não é um teste formal nem uma leitura causal. |
| Como garantiram equivalência da exportação? | Comparação numérica com o bundle de referência no desenvolvimento e nas partições medidas. O código aplica a mesma curva de spline fundida e os mesmos limiares. |
| A latência cabe em um CLP? | Medimos no Xeon em uma thread, com uma leitura por vez. CLP e Cortex-M precisam de uma implementação no alvo e medição da cadeia completa com aquisição e controle. |
| O que confere integridade ao protocolo? | As partições são fixas. Randomização, escalonadores e síntese ficam no treino do fold. A receita, limiar e hashes precedem a avaliação. Os testes tiveram exposição histórica documentada. |
| O que faria numa extensão? | Coletaria sala e planta inéditas com regimes documentados. Repetiria avaliação do congelado e ajustaria política operacional apenas na validação da instalação. |

