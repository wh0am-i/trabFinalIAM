# Guia de estudo e arguição

> Registro histórico da rodada. A seleção para apresentação e submissão consta no [relatório da entrega acadêmica](../../reports/RELATORIO_DA_ENTREGA.md).

A apresentação dispõe de 15 minutos, cerca de oito para Matheus e sete para Pedro. Reserve cinco minutos para a arguição.

## Modelos congelados

### OCCUPANCY

Modelo stack-02 em etapa4. Visão physical. p95 em CPU 2.189 ms por leitura. 

Receita registrada em runs/etapa4/occupancy/confirmation/stack-02.json.

A família stack está descrita na metodologia do notebook.

- academic_blocks · F1 0.9856, recall 1.0000, FP 10, FN 0.
- official_earlier · F1 0.9330, recall 0.9383, FP 71, FN 60.
- official_later · F1 0.8258, recall 0.9082, FP 597, FN 188.

### CCPP

Modelo mix-05 em etapa4. Visão raw. p95 em CPU 2.524 ms por leitura. 

Receita registrada em runs/etapa4/ccpp/confirmation/mix-05.json.

Combinação de previsões, com pesos [0.85, 0.15000000000000002]. Cada nível de V ajusta um pequeno kernel de Matérn aos resíduos, interpolando com o modelo geral conforme a distância. Uma regressão ponderada entre vizinhos calcula a previsão no entorno da leitura.

- ccpp · RMSE 2.7549 MW, MAE 1.7612 MW, R² 0.9742.

## Perguntas da banca

**Por que a luz pode falhar como sensor de ocupação?** Iluminação diurna, lâmpadas apagadas em horários ocupados e mudanças de escala alteram a associação com presença. CO₂ e sua dinâmica ajudam, mas ventilação e persistência também mudam o sinal.

**Como os atributos físicos são usados?** Ocupação inclui pressão de vapor, entalpia e ponto de orvalho aproximados. Na usina, temperatura absoluta e pressões parciais permitem estimar densidade de admissão. Compare as versões físicas com controles crus na matriz de cobertura.

**Como foi gerado dado sintético?** Interpolação, mixup, perturbação correlacionada, deriva, SMOTE, cópula, CTGAN, TVAE, difusão, reconstrução física e regiões difíceis usam somente o treino de cada fold. Séries causais usam sequências reais. Compare razões e variantes pareadas antes de atribuir o ganho à síntese.

**Por que é possível ter AUC alta e muitos falsos negativos?** AUC mede a ordenação de escores. O recall depende da posição do limiar. No oficial posterior da Etapa 3, AUC de 0,99665 coexistiu com 406 falsos negativos.

**Por que a logística antiga pareceu tão forte?** Ela publicou os dois períodos oficiais sob um split aleatório por linha diferente dos folds do estudo complementar. O diagnóstico reestima a receita histórica sob ambos os regimes e mantém os indicadores lado a lado.

**Como interpretar RMSE e MAE?** Ambos estão em MW. RMSE dá peso maior aos erros extremos. O estudo por vácuo disjunto examina transferência a níveis sem suporte específico, enquanto o holdout primário mede interpolação na mesma planta.

**Como foi medida a latência?** Uma leitura desde os sensores, com preprocessamento e janela causal quando aplicável, em processo CPU aquecido. RSS e bytes do arquivo medem aspectos diferentes. O sistema real ainda precisa de teste no dispositivo de implantação.

**Onde há limitações?** Os oficiais já foram consultados historicamente. Há poucos dias e uma sala no Occupancy, além de uma planta em plena carga e cronologia não confiável no CCPP. A escolha desta rodada usou só validação interna.

O relatório de exploração e a decisão JSON documentam as ablações, as falhas, os critérios e os candidatos que chegaram à confirmação.
