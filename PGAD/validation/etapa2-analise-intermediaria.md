# Seleção antes dos testes

## Occupancy · primeira rodada

Em cinco folds e duas seeds, XGBoost liderou com F1 OOF 0,99140. A mesma configuração obteve 0,98872 com dados reais e visão física, e 0,96194 com dados reais e visão crua. O ganho de 0,00268 com Mixup de 10% é pequeno diante do DP de 0,00272 entre seeds. O refinamento preserva o controle real, testa proporções vizinhas e reduz profundidade ou número de árvores em propostas específicas.

LightGBM real teve 0,98635. A melhor configuração CatBoost chegou a 0,98397 com dados reais contra 0,97275 no equivalente com SMOTE. As melhores versões de k-NN e RF ficaram em 0,97808 e 0,97600. O RF desta rodada teve p95 de 19,200 ms, justificando testar uma configuração menor. Alguns algoritmos podem ter p95 menor que o XGBoost, então a fronteira usa também tamanho serializado.

A GRU de oito leituras foi de 0,98729 a 0,91228 entre seeds. A janela compacta justifica repetir o ajuste e verificar comprimentos vizinhos. O aluno PGAD cru obteve 0,80767 em média e o controle físico com a mesma receita chegou a 0,94665. O comitê completo correspondente obteve 0,97342. O refinamento preserva o controle e testa alunos com atributos físicos, pesos auxiliares menores e professores XGBoost/CatBoost.

A shortlist, os controles e os parâmetros estão em `config/etapa2-refino-occupancy.json`. Os números são de validação.

## CCPP · primeira rodada

XGBoost, CatBoost e LightGBM com sensores crus chegaram, respectivamente, a RMSE OOF confirmado de 3,13475, 3,21036 e 3,21279 MW. O controle com atributos físicos no XGBoost, mantendo os demais parâmetros, teve 3,23688 MW. Em CatBoost e LightGBM os controles físicos tiveram 3,24728 e 3,23369 MW. Nesta rodada, versões com boosting e sensores crus dominaram, apesar de ganhos pareados da engenharia física em outras famílias.

O XGBoost de 500 árvores mediu p95 de 1,093 ms e cerca de 4.929 KiB. CatBoost usou cerca de 2.060 KiB, LightGBM 1.372 KiB. Random Forest chegou a 3,40393 MW e 114.021 KiB. No ExtraTrees, +25% local/física reduziu 3,42245 para 3,41645 MW no controle pareado. Esse ganho é pequeno frente à distância dos boosters e ao tamanho do bundle de cerca de 214 mil KiB.

O refinamento prioriza boosting cru, receitas menores e mais profundas, síntese local em proporções baixas e comitês com os melhores boosters. Mantém a hipótese monotônica de LightGBM e os controles de ensemble e PGAD. As propostas são orientadas pelos folds, incluindo medições de inferência em desenvolvimento.

Após a confirmação integral de CCPP, o stacking ficou em 3,19515 MW e o ensemble em 3,27421 MW. Os dois usaram cerca de 117 MiB serializados e p95 de 43,87 ms e 42,30 ms. A variante PGAD confirmada ficou em 4,16427 MW e o comitê correspondente, ajustado em todo o treino do fold, em 3,90151 MW. O controle de síntese PGAD real obteve 4,16779 MW. Esses resultados apoiam manter destilação e comitês como controles, com professores boosting no refinamento.
