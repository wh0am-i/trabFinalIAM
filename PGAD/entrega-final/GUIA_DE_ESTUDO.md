# Guia de estudo · Desafio Final IAM

> Registro histórico da rodada. A seleção para apresentação e submissão consta no [relatório da entrega acadêmica](../../reports/RELATORIO_DA_ENTREGA.md).

Matheus Covre de Queiroz e Pedro Dias Sartorio

## Resultados que devem estar na ponta da língua

| Métrica | Amostra | Modelo final | Original comparável |
| --- | --- | --- | --- |
| F1 | UCI anterior | 0,96087 | 0,97146 |
| F1 | UCI posterior | 0,89267 | 0,97933 |
| RMSE | Holdout CCPP | 2,75880 MW | 3,53760 MW |
| p95 CPU | 512 leituras Occupancy | 0,618 ms | Protocolo diferente |
| p95 CPU | 512 leituras CCPP | 0,858 ms | Protocolo diferente |

## Receitas efetivamente entregues

**Occupancy · 9c4a994f5cdeebbb47.** Modelo confirmado na Etapa 6.

Principal **0,992665**, alternativo **0,990006** e desvio entre seeds **0,000000**.

- **75,0% · Logística aditiva.** Luz, CO₂. +50% de light-domain. 28 nós quadráticos · C 0,159. Escalonador robust. Peso da classe positiva 0,97198. Peso relativo de cada exemplo sintético 0,35.
- **25,0% · Logística aditiva.** Luz, CO₂ em 12 leituras. Dados reais. 20 nós quadráticos · C 0,032. Escalonador robust. Peso da classe positiva 1,51980. 

**CCPP · 551c8db484f02af3d6.** Modelo confirmado na Etapa 6.

Principal **2,616770**, alternativo **4,606623** e desvio entre seeds **0,000000**.

- **50,0% · Kernel por nível de vácuo.** AT, V, AP e RH padronizados. Dados reais. 4 nós cúbicos · 9 vizinhos. Distância ponderada `[1.3422067, 10.5544615, 2.8958693, 0.3865156]`, largura 0.55 e ridge local 0.06. Peso da correção residual 1.0. Kernel com escala 0.6624, regularização 0.42, raio 4.0 e força máxima 0.8.
- **50,0% · Ridge local.** AT, V, AP e RH padronizados. Dados reais. 5 nós cúbicos · 6 vizinhos. Distância ponderada `[0.1945243, 84.6851736, 0.4265476, 0.076741]`, largura 0.4 e ridge local 1.0. Peso da correção residual 0.95. 

O limiar de presença é **0,4262446182**. No UCI posterior, a AUC ROC foi **0,99574**, com **489 FP** e **3 FN**. No CCPP, o MAE foi **1,75234 MW** e R² **0,97410**.

## Roteiro oral

| Responsável | Slides | Duração | Foco |
| --- | --- | ---: | --- |
| Matheus | 1–3 | 2:00 | Perguntas industriais, sensores, escopo e proteção dos conjuntos |
| Matheus | 4–6 | 2:30 | Física do ambiente, atributos derivados e mudança entre períodos |
| Matheus | 7–10 | 3:30 | Arquitetura, escolha do limiar, F1 e robustez |
| Pedro | 11–13 | 2:45 | Brayton e Rankine, termofluidos e arquitetura residual |
| Pedro | 14–16 | 2:40 | Holdout de potência, resíduos e comparação de modelos |
| Pedro | 17–18 | 1:35 | Latência CPU, decisões de implantação, resultados e limites |
| Dupla | 19 em diante | Reserva | Detalhes para os cinco minutos de arguição |

O primeiro bloco dura oito minutos e o segundo sete. Usem os comentários dos slides para ensaiar como separar validação, teste e contas de latência. Guarde os benchmarks históricos completos e detalhes de regularização para a arguição.

## Física e formulação

**Occupancy.** As entradas são temperatura em °C, umidade relativa em %, iluminância em lux, CO₂ em ppm e razão de umidade em kg de água por kg de ar seco. O estimador devolve um escore de ocupação. Data identifica ordem e descontinuidades. Luz pode responder imediatamente à chegada da pessoa, mas também reflete iluminação natural e luz deixada ligada. CO₂ se acumula por respiração, se dissipa por ventilação e pode continuar alto após a saída. Temperatura e umidade dependem de clima, HVAC e presença. A EDA contrasta histogramas por classe, dispersão luz × CO₂ e Pearson no desenvolvimento. Associação observada orienta atributos e hipóteses.

**CCPP.** Uma turbina a gás no ciclo Brayton comprime ar, recebe calor por combustão e produz trabalho por expansão. Recuperação de calor alimenta o ciclo Rankine, que usa vapor, turbina e condensador. A temperatura de admissão AT em °C, AP em mbar e RH em % afetam densidade e vazão mássica. A condição de condensação V em cm Hg se relaciona à expansão da turbina a vapor. PE é potência elétrica líquida em MW a plena carga. A correlação da base entre AT e PE é fortemente negativa. A dispersão por V combina efeitos de regimes da planta e de condensação.

O vapor é aproximado por $p_v=(RH/100)610{,}94\exp[17{,}625T/(243{,}04+T)]$ em Pa. A entalpia usa $h=1{,}006T+w(2501+1{,}86T)$ em kJ/kg de ar seco. Para densidade, $p_d=100AP-p_v$, $T_K=T+273{,}15$ e $\rho=p_d/(287{,}05T_K)+p_v/(461{,}495T_K)$. O original usava AP/T como proxy e AT × V como interação. Luz × CO₂ e ponto de orvalho aproximado eram os atributos originais de sala. O notebook usa controlo pareado cru versus físico para verificar impacto por família. Em Etapa 4, CatBoost de Occupancy ganhou F1 ponderado em dois pares, enquanto a adição de física em aditivos perdeu nesses pares. Em CCPP, LightGBM obteve ganho mediano de 0,00901 MW em 90 pares e houve perdas em outras famílias. Associação de um atributo com o alvo é diferente de contribuição incremental no modelo.

## A matemática da classificação

Regressão logística calcula $p=\sigma(f)$, com $\sigma(u)=1/(1+e^{-u})$. Na logística simples, $f=b+\sum_j\beta_j z_j$. Na logística aditiva, cada atributo recebe bases spline e o logito torna-se

$$
f=b+\sum_{j=1}^d g_j(z_j),\qquad
g_j(z)=\sum_m\beta_{jm}B_{jm}(z).
$$

Aqui $z$ denota o valor após a padronização adequada. StandardScaler usa média e desvio do treino. RobustScaler usa mediana e intervalo interquartil do treino. Splines quadráticas usam nós e coeficientes ajustados com a mesma partição e capturam curvas suaves por atributo. A perda supervisionada é entropia cruzada. Os pesos de classe e amostra multiplicam a contribuição de cada exemplo. A regularização L2 penaliza magnitude dos coeficientes. O hiperparâmetro $C$ é inverso da intensidade da penalidade. L1 pode zerar coeficientes e elastic net combina as penalidades. São famílias e ablações estudadas sob o mesmo protocolo.

Em um comitê, os escores dos membros são combinados como $p=\sum_m w_m \sigma(f_m)$ e a decisão é $p\geq\theta$. Os pesos de comitê, pesos de classe, pesos de exemplos sintéticos e o limiar desempenham papéis distintos. Um ramo temporal pode receber luz e CO₂ atuais, velocidade por minuto, média, desvio padrão e diferença até a primeira leitura da janela. A janela é causal e reinicia nas fronteiras de partição ou lacunas maiores que 90 s. A lista de índices e os parâmetros exatos constam em modelos/perfis-e-paridade.json. A comparação externa com a logística original deve usar os mesmos arquivos UCI. Suas métricas internas por linha e as janelas/blocos do estudo complementar usam protocolos diferentes.

## A matemática da regressão

Em ambos os ramos residuais de CCPP, uma tendência global $g_m(z)$ soma funções spline cúbicas com ridge. Para cada ponto de treino, calculamos $e_i=y_i-g_m(z_i)$ e ajustamos um modelo residual $r_m(z)$. A saída do ramo é $\hat y_m=g_m(z)+\lambda_mr_m(z)$. Um comitê combina as saídas pelos pesos indicados na receita.

Na vizinhança, a distância anisotrópica usa pesos diferentes sobre AT, V, AP e RH. No caso Manhattan, $d_i=\sum_j m_j|z_{ij}-z_j|$. Uma árvore k-d consulta $k$ vizinhos. A banda local é $h=b\max(d_k,10^{-8})$. Os pesos dos resíduos são proporcionais a $(1+(d_i/h)^2)^{-p}$. Ridge penaliza inclinações do plano local. O intercepto do plano no ponto consultado corrige a tendência global. Uma penalização alta aproxima essa correção de uma média local. O valor dos pesos é uma escolha preditiva em coordenadas padronizadas, sem unidade causal de MW por sensor.

No especialista por vácuo, um nível de V padronizado e arredondado a oito casas exige pelo menos três exemplos. Os residentes desse nível relacionam resíduos com AT, AP e RH. O kernel já empregado do tipo Matérn 3/2 é $(1+r)e^{-r}$, onde $r$ é distância ajustada pela escala. A Etapa 6 também testou as formas $e^{-r}$ e $(1+r+r^2/3)e^{-r}$, equivalentes às famílias Matérn 1/2 e 5/2 sob parametrização de escala apropriada. A regularização diagonal resolve $(K+\eta I)\alpha=e-\bar e$. A combinação com ridge local geral tem força decrescente conforme a distância do segundo vizinho. Para V ausente, a tendência e o preditor local geral seguem disponíveis. O GroupKFold mede explicitamente esse regime.

## Metodologia e percurso experimental

Occupancy usa 8.143 leituras no treino UCI. Agrupa-se em blocos de 120, estratifica-se pela prevalência e reservam-se 1.680 em blocos. A purga deixa 5.713 para desenvolvimento. Os cinco folds progressivos têm embargo de 30 leituras e os quatro cortes de confirmação usam 45. Os dois UCI contêm 2.665 e 9.752 leituras. CCPP parte das 9.568 linhas da primeira aba. Deduplicar 41 antes da divisão deixa 7.621 para desenvolvimento e 1.906 no holdout seed 42. As mesmas linhas de avaliação foram utilizadas originalmente. O KFold principal é fixo e embaralhado.

OOF quer dizer fora do ajuste do estimador daquele fold. A escolha de limiar exclui as previsões do fold avaliado. O diagnóstico prequencial exclui também folds seguintes da calibração. A média de três seeds mede estabilidade do ajuste nas mesmas divisões. Simulações incluem luz reduzida/aumentada, CO₂ reduzido, ruído e deriva. São cenários de estresse, com plausibilidade física suposta. Na Etapa 6, 62% da nota robusta de cada protocolo pondera F1 nominal, 13% o prequencial, 15% a média dos estresses e 10% o menor estresse. A nota final usa 80% da média robusta principal e 20% do alternativo. Guardas de F1 nominal principal e alternativo, ganho robusto mínimo e teto de p95 permitem comparar de forma disciplinada com a 5B.

**Síntese.** Interpolação local, Mixup, SMOTE, ruído, deriva, física, cópula, CTGAN, TVAE e difusão foram estudados. A comparação correta emparelha família, seed, treino e diferença única de versão. Na Etapa 2, o XGBoost de Occupancy com Mixup +10% obteve 0,97997 em três seeds, e o controle real 0,98872. Em CCPP, o local +25% produziu mediana de −0,00091 MW de redução em 53 pares, com ganhos em parte deles. Não generalize esses números para todos os modelos. O OOF confirma receitas inteiras. Uma ablação pareada é a evidência apropriada para isolar a contribuição de cada intervenção.

**Destilação.** A hipótese original do estudo complementar é transferir conhecimento de professores para um aluno de menor custo. A função de perda combina supervisão, termo de rótulo suave e termo físico auxiliar. Os professores aprendem com parte real anterior e geram os alvos em outro trecho real segregado. A perda física reconstrói entalpia ou densidade a partir dos sensores. Os estudos incluem aluno supervisionado, sem cabeça física e comitê completo. O pipeline avalia essa hipótese junto a métodos lineares, árvores, redes, vizinhos e modelos residuais. As receitas vencedoras são escolhidas com os critérios medidos, independentemente da presença de destilação.

**Redes.** A MLP propaga sinais em camadas densas, usando ativações não lineares e ajuste por retropropagação. A CfC da família LNN representa dinâmica de estados por uma formulação contínua em forma fechada, com parâmetros aprendidos. Curvas de treino ajudam a identificar desaceleração ou platô. A generalização depende das partições de avaliação. O notebook treina três clássicos e uma MLP em CPU como controles acadêmicos. As tabelas arquivadas incluem redes CUDA e comparativos históricos sob protocolos distintos.

## Métricas, generalização e implantação

- **Precision** $TP/(TP+FP)$ indica quantas detecções de presença correspondiam a ocupação. **Recall** $TP/(TP+FN)$ indica que fração da presença foi detectada. **F1** $2TP/(2TP+FP+FN)$ é a média harmônica. F1 depende do ponto de operação e da distribuição das classes.
- **ROC AUC** avalia ordenação em vários limiares. Uma AUC alta pode coexistir com F1 inferior no limiar fixado. A matriz de confusão normalizada mostra taxas condicionais por classe real. A matriz de absolutos evidencia quantos eventos podem acionar mal luz ou HVAC. O custo relativo $(FP+3FN)/n$ é uma hipótese de engenharia. Calibração de economia, conforto, histerese e falhas exigiria medição em campo.
- **RMSE** $\sqrt{\sum_i(y_i-\hat y_i)^2/n}$ dá peso maior a erros grandes e tem unidade MW. **MAE** $\sum_i|y_i-\hat y_i|/n$ mede a magnitude típica. **R²** $1-\mathrm{SSE}/\mathrm{SST}$ mede o ganho sobre prever a média. Resíduos $y-\hat y$ positivos significam subprevisão. O gráfico por decil informa mudanças da dispersão com potência prevista. Variações de desvio padrão descrevem a amostra e ajudam a discutir heterocedasticidade.
- **Latência.** Os números locais usam 512 consultas, uma thread e cálculos completos desde o buffer bruto. O p95 é menor que o tempo de 5% das leituras. A medição original em lote fornece outra estatística. RSS inclui o Python e bibliotecas, e tamanho serializado mede o arquivo do modelo. Transporte ao CLP ou microcontrolador exige validação de uma implementação própria.
- **Equivalência.** A combinação $\sum_m\beta_m B_m(z)$ vira poucos polinômios por trecho. O esquema de Horner avalia um quadrático como $(az+b)z+c$ e generaliza ao cúbico. A comparação usa as mesmas saídas esperadas, scores, classes e leituras. Otimização algébrica preserva a receita congelada. Se um ramo tem peso zero, removê-lo é uma transformação equivalente.

## Como explicar os limites

Medianas por período mostram que a distribuição dos sensores muda mesmo quando se condiciona à classe. Características da sala, iluminação e ventilação são hipóteses plausíveis para essa diferença. As bases fornecidas cobrem uma sala e uma planta em plena carga. As mesmas partições oficiais apareceram no histórico. Na Etapa 6, as receitas vieram da validação antes de avaliação oficial, com reuso da métrica anterior para uma receita retida. Uma nova coleta com instalações, períodos e manutenção documentados daria evidência independente. Toda afirmação de implantação deve identificar hardware, pré-processamento e o que estava dentro da medição.

- [Guia de arguição](GUIA_DE_ARGUICAO.md)
- [Resultados detalhados](reports/RESULTADOS.md)
- [Comparativo](reports/COMPARATIVO.md)
- [Roadmap experimental](../ROADMAP.md)
- [Notebook executado](notebooks/IAM_DesafioFinal_PGAD.ipynb)
- [Apresentação com notas](reports/IAM_DesafioFinal_Apresentacao_PGAD.pptx)

