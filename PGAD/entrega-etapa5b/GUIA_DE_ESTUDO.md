# Guia de estudo e arguição · estudo complementar

> Registro histórico da rodada. A seleção para apresentação e submissão consta no [relatório da entrega acadêmica](../../reports/RELATORIO_DA_ENTREGA.md).

Matheus Covre de Queiroz e Pedro Dias Sartorio

## Números que a dupla deve saber

O congelamento ocorreu em **16:51:32 BRT**. As métricas oficiais foram gravadas às 17:16:59 (Occupancy) e 17:17:04 (CCPP).

- **Occupancy** · média OOF principal **0,99494**, quatro cortes adicionais **0,99233**, nota **0,99441** e limiar congelado **0,48887823**. Diferença frente à logística original de **-2,29** e **-7,54 p.p. de F1** nos arquivos UCI.
- **CCPP** · validação **2,61875 MW** e holdout **2,75540 MW**. Redução de **22,11%** frente ao Random Forest original. O holdout da Etapa 4 obteve RMSE **0,00047 MW menor**. A decisão permaneceu congelada.

| Partição de Occupancy | F1 | Precision | Recall | AUC ROC | FP | FN |
| --- | --- | --- | --- | --- | --- | --- |
| Blocos reservados | 0,98417 | 0,97159 | 0,99708 | 0,99858 | 10 | 1 |
| UCI anterior | 0,94856 | 0,94856 | 0,94856 | 0,98873 | 50 | 50 |
| UCI posterior | 0,90394 | 0,91248 | 0,89556 | 0,99471 | 176 | 214 |

No CCPP, MAE **1,75202 MW**, R² **0,97417**, viés residual **-0,05227 MW** e p95 do erro absoluto **4,59895 MW**.

Latências medianas da exportação equivalente **0,726 ms** em Occupancy e **0,926 ms** em CCPP. Cada execução mede 512 leituras com pré-processamento. Consulte as três repetições e a tabela de todas as etapas no [comparativo](reports/COMPARATIVO.md).

## Roteiro para 15 minutos

| Pessoa | Slides | Tempo | Mensagem a transmitir |
| --- | --- | ---: | --- |
| Matheus | 1–3 | 2:00 | Formular os dois problemas e dizer o que foi congelado |
| Matheus | 4–7 | 2:50 | Explicar sensores, análise física, blocos e atributos |
| Matheus | 8–11 | 3:10 | Explicar F1, comitê aditivo, divergência entre validação e UCI, limiar |
| Pedro | 12–15 | 3:45 | Explicar a usina, a tendência global, a correção local e o holdout |
| Pedro | 16–18 | 3:15 | Discutir ablações, implantação e conclusões com os limites |
| Dupla | 19–23 | Reserva | Abrir quando a banca pedir dados adicionais |

Treinem a passagem no slide 11. O relógio deve marcar 8:00 quando Pedro começar. Os 5 minutos posteriores ficam para arguição. Cada resposta pode começar pelo resultado e citar a partição que o sustenta.

## 1. Contexto mecatrônico e EDA

**Occupancy.** As cinco entradas são temperatura em °C, umidade relativa em %, iluminância em lux, CO₂ em ppm e razão de umidade em kg/kg de ar seco. O alvo é presença 0/1. A data ordena a sequência e detecta lacunas. A luz reage rapidamente à ação de pessoas, mas pode ficar acesa com sala vazia e mudar com luz natural. O CO₂ tende a subir com respiração e depende da ventilação e da mistura no recinto. Por isso, mudanças no CO₂ carregam informação distinta do nível instantâneo. A mediana de luz no desenvolvimento é 0 lux. A prevalência de ocupação no desenvolvimento é 21,18%. Mostrem esses valores junto à dispersão luz–CO₂ e à distribuição por partição.

**CCPP.** A turbina a gás executa um ciclo Brayton, e o calor do escape alimenta um ciclo Rankine a vapor. AT em °C afeta densidade e vazão mássica na admissão. AP em mbar e RH em % alteram a composição e a densidade do ar. O vácuo de exaustão V em cm Hg representa a condição de condensação e se relaciona ao trabalho que o vapor pode fornecer. PE é potência elétrica líquida em MW a plena carga. A dispersão AT × PE mostra a tendência decrescente. A correlação da planta combina efeitos de regime, clima e controle.

**Atributos físicos testados.** Aproximamos pressão de vapor por $p_v=(RH/100)\,610{,}94\exp(17{,}625\,T/(243{,}04+T))$ em Pa. A entalpia do ar úmido usa $h=1{,}006T+w(2501+1{,}86T)$ em kJ/kg de ar seco. Em CCPP, $\rho=(100AP-p_v)/(287{,}05T_K)+p_v/(461{,}495T_K)$, com $T_K=T+273{,}15$. Em Occupancy, a interação luz × CO₂ tem interpretação empírica, enquanto entalpia, pressão de vapor e ponto de orvalho têm interpretação física. Transformações determinísticas dos sensores podem facilitar o ajuste. O efeito varia por família. O notebook mostra pares cru versus físico com os mesmos folds. A mediana da Etapa 4 favoreceu física em CatBoost de Occupancy em +0,02887 F1 ponderado em dois pares, e foi −0,02608 para modelos aditivos em dois pares. Em CCPP, LightGBM teve ganho mediano de 0,00901 MW em 90 pares e Random Forest de 0,03358 MW em dois. Os vencedores adotam sensores crus, com contexto temporal de luz e CO₂ em Occupancy.

## 2. Seleção e proteção dos dados

1. **Occupancy.** As 8.143 leituras de treino UCI são agrupadas em blocos de 120, estratificados pela prevalência de ocupação. A seed 42 reserva 1.680 linhas. A purga de vizinhança remove do desenvolvimento as leituras que ficam a até 30 posições dos blocos reservados. Restam 5.713 linhas para desenvolvimento. Os cinco folds progressivos treinam somente no passado, com embargo de 30 posições no desenvolvimento. Cada janela é causal, termina na leitura corrente e reinicia quando a diferença é superior a 90 s ou a sequência deixa de crescer. Antes de haver 12 leituras contíguas, a primeira leitura disponível preenche o histórico.
2. **CCPP.** Das 9.568 linhas da primeira aba, 41 duplicatas exatas são removidas antes do split. Restam 9.527, com 7.621 para ajuste e 1.906 para holdout, seed 42. A lista de linhas no holdout é a mesma do projeto original. O desenvolvimento usa cinco folds embaralhados (seed 84). Em validação adicional, GroupKFold mantém todos os exemplos de um mesmo nível de V no mesmo lado entre ajuste e validação. Isso desabilita o especialista daquele nível e testa transferência por meio das correções e tendências gerais.
3. **Pré-processamento.** Escaladores e splines aprendidas veem o treino de cada fold. Síntese é gerada a partir desse treino. A destilação histórica isolou um trecho real interno para receber alvos dos professores. O aluno combina supervisão, alvo suave e reconstrução física auxiliar. As ablações do slide 16 pertencem à Etapa 2. A combinação vencedora de cada eixo veio de outras famílias.
4. **OOF e limiar.** OOF marca predições de cada fold que ficaram fora do ajuste daquele estimador. Para avaliar F1 da Etapa 5A, o limiar de um fold é aprendido nas previsões dos outros. O diagnóstico prequencial restringe a calibração a folds precedentes, com 0,5 até haver positivos anteriores. A nota de confirmação é $0{,}8\bar F_1+0{,}2F_{1,4\ cortes}$. Os quatro cortes confirmatórios têm embargo de 45 posições. A média principal usa seeds 42, 137 e 913 nos mesmos folds. O limiar implantado vem do OOF integral da seed 42.
5. **CCPP e desempate.** O critério é RMSE dos folds principais. Dentro de 0,001 MW do menor RMSE confirmado, o p95 desempata os candidatos que passaram no controle de vácuo. O menor RMSE foi 2,618288 MW, com p95 1,063 ms. O escolhido fez 2,618753 MW, p95 0,956 ms e menor erro agrupado que esse comparador. O erro agrupado foi de 4,57933 MW no escolhido, frente a 4,59412 MW da Etapa 4 e 4,68542 MW na Etapa 3. Outro candidato da Etapa 4 alcançou 4,52847 MW agrupado, com RMSE principal maior, 2,62463 MW.
6. **Exposição histórica.** O projeto original e as Etapas 3 e 4 consultaram os arquivos UCI e o holdout CCPP. O original usou outro split interno de Occupancy, que contém linhas hoje reservadas por blocos. A Etapa 5A trabalhou no desenvolvimento e selou a decisão antes da avaliação da 5B. Os verificadores de exportação usam as partições oficiais para confirmar paridade numérica. A exposição acumulada limita o valor confirmatório dos testes. Repetir seeds nos mesmos dados mede sensibilidade do ajuste. Uma avaliação independente exigiria novos períodos, prédios ou usinas.

## 3. Occupancy · receita e matemática

**Comitê 02ab727071d57b00f9.** Duas regressões logísticas aditivas recebem bases de B-splines de grau 2, com 20 nós por atributo. Para um membro $j$, o escore é

$$
s_j(x)=\sigma\!\left(b_j+\sum_{\ell}\sum_m\beta_{j,\ell m}B_{j,\ell m}(z_\ell)\right),
\qquad \sigma(u)=\frac{1}{1+e^{-u}}.
$$

O ajuste usa log-loss ponderada e regularização L2. O parâmetro $C$ é inverso da intensidade da regularização. Splines por sensor dão curvas suaves e permitem mudanças de inclinação. A soma preserva a estrutura aditiva dentro de cada ramo. O comitê usa $p=0{,}65s_1+0{,}35s_2$ e indica ocupação se $p\geq0{,}48887823409475506$. A calibração probabilística desse escore em campo exigiria validação adicional.

| Ramo | Dados e entradas | Ajuste e peso |
| --- | --- | --- |
| Instantâneo | Cinco sensores crus. Acrescenta 10% de exemplos em blocos de 30 leituras, com deslocamento comum de sensores por bloco | StandardScaler. $C=0{,}064283$, classe positiva ×1,82424, exemplos sintéticos ×0,65 no ajuste. Peso 0,65 no comitê |
| Causal | Apenas dados reais. Luz e CO₂ atuais, primeira diferença por minuto, média, desvio padrão e mudança desde o começo da janela de 12 leituras | RobustScaler por mediana e intervalo interquartil. $C=0{,}031797$, classe positiva ×1,51980. Peso 0,35 no comitê |

O gerador de deriva sorteia blocos no treino e preserva os rótulos originais. O desvio de cada deslocamento usa 7% do desvio do sensor no treino. A lógica é expor o modelo instantâneo a mudanças de nível correlacionadas dentro de um bloco. As amostras sintéticas ficam no ramo instantâneo. A média OOF principal do comitê foi 0,994936. Na seed 42, o F1 cruzado foi 0,994610 e o prequencial 0,995582. Os membros isolados tiveram F1 cruzado 0,992665 e 0,993631 nessa seed. Esses números comparam os membros completos. O cache contém a receita com deriva do primeiro membro e carece do par idêntico sem deriva. As ablações anteriores oferecem evidência sobre síntese por família, com efeitos positivos e negativos. Na Etapa 2, o Mixup +10% de XGBoost variou de 0,99140 em duas seeds a 0,97997 em três, frente a 0,98872 do controle real nas três.

**Comparação com a logística simples.** A original empregava RobustScaler, ponderação balanced, $C=2{,}72255$, informações instantâneas e duas combinações físicas. Desenvolveu-se sob split estratificado por leitura. Seu F1 publicado de 0,97146 e 0,97933 nos UCI foi reproduzido na Etapa 4. Ao reajustar a receita nos folds estudo complementar, a seed 42 fez F1 0,86252 com corte 0,5 e 0,81293 com o critério cruzado 5A. A melhor variante logística simples confirmada 5A obteve nota 0,98287, abaixo de 0,99441 do comitê aditivo. O resultado externo favorece a logística histórica. A reavaliação com o mesmo protocolo de desenvolvimento favorece o comitê e foi a base da entrega.

## 4. CCPP · receita e matemática

**Comitê 8495697c31fe45bc81.** Ambos os membros usam os quatro sensores reais AT, V, AP e RH, com a mesma padronização. Cada ramo aprende uma tendência $g_m(z)=b_m+\sum_{\ell,k}\beta_{\ell k}B_{\ell k}(z_\ell)$ de splines cúbicas com ridge. Sobre os erros reais $e_i=PE_i-g_m(z_i)$, o ramo aprende a função residual $r_m$. A saída é

$$
\widehat{PE}=0{,}65\big(g_1(z)+r_1(z)\big)+0{,}35\big(g_2(z)+0{,}95r_2(z)\big).
$$

| Ramo | Tendência | Correção residual |
| --- | --- | --- |
| vacuum-kernel | 7 nós, ridge 4,0 | Ridge local geral com 8 vizinhos, banda 0,55 e penalidade 0,06. Métrica AT/V/AP/RH = 1,305959 / 10,06301 / 2,21989 / 0,411499. Especialista kernel por V, escala 0,65, regularização diagonal 0,35, força máxima 0,80 e raio 3,2 |
| local-linear | 4 nós, ridge 0,05 | Ridge local geral com 6 vizinhos, banda 0,40 e penalidade 1,0. Métrica AT/V/AP/RH = 0,19722 / 69,58256 / 0,45486 / 0,08337. O resíduo recebe peso 0,95 |

**Vizinhança.** Nos dois ramos, a árvore k-d encontra os vizinhos pela distância Manhattan ponderada $d(z,z_i)=\sum_j m_j|z_j-z_{ij}|$. A largura local é $h=b\max(d_k,10^{-8})$, com $d_k$ a distância ao último vizinho. Os pesos são proporcionais a $(1+(d_i/h)^2)^{-1{,}5}$. A regressão ridge local ajusta o resíduo em coordenadas centradas na consulta. A estimativa na própria consulta é o intercepto local. Isso combina a tendência global com diferenças próximas em sensores e regime.

**Especialista em vácuo.** O primeiro ramo agrupa V padronizado, arredondado a oito casas, e aprende kernel ridge onde há três ou mais exemplos. Dentro do grupo, a distância euclidiana ponderada usa AT/AP/RH. O kernel é $\kappa(r)=(1+r)e^{-r}$, com $r=d/0{,}65$. A solução $(K+0{,}35I)^{-1}(e-\bar e)$ ajusta coeficientes em torno da média residual do grupo. O peso da correção específica é $0{,}80/[1+(d_2/3{,}2)^2]$, em função do segundo vizinho. Quando V não tem especialista, prevalece o preditor local geral. Os valores de peso da distância são hiperparâmetros preditivos em espaço padronizado. Eles não estimam derivadas físicas de potência.

**Resíduos e extrapolação.** O desvio residual por decil de potência prevista varia de 2,29 a 4,00 MW. A maior dispersão aparece no decil superior. Usar a reta de 45° para explicar aproximação global e o gráfico de resíduos para destacar erros maiores e possível não uniformidade de variância. O viés usa $PE-\widehat{PE}$. O sinal negativo observado corresponde a leve sobreprevisão. Em níveis de vácuo disjuntos, o RMSE sobe a 4,57933 MW. Transferir para outra carga, usina ou sequência temporal exige nova validação.

## 5. Métricas e operação

- **Precision** $TP/(TP+FP)$ responde quantos acionamentos preditos correspondem à sala ocupada. **Recall** $TP/(TP+FN)$ responde que fração da presença foi capturada. **F1** $2TP/(2TP+FP+FN)$ equilibra as duas com média harmônica. F1 depende do corte e da distribuição de classes. Acurácia também valoriza TN. Ela pode ser alta mesmo com falsos negativos relevantes.
- **ROC AUC** mede ordenação sobre vários limiares. A área de precisão–revocação enfatiza a classe positiva. No período posterior, ROC AUC 0,99471 coexistiu com recall 89,56%, F1 0,90394 e 214 FN no corte congelado. Houve 176 FP, ante 597 da Etapa 4, e 26 FN a mais. A Etapa 5B melhorou F1 naquele período, com uma troca entre tipos de erro.
- **Custo industrial** $(FP+3FN)/n$ ilustra conforto e desperdício. Os pesos são relativos e a Etapa 5B escolheu por F1 nominal. Em campo, o custo depende de ocupação, energia, tempo de resposta, histerese e segurança dos atuadores. Use a matriz normalizada por classe para comparar taxas em partições com prevalência diferente.
- **RMSE** $\sqrt{\sum(y-\hat y)^2/n}$ está em MW e dá maior peso a erros grandes. **MAE** é a média de $|y-\hat y|$. **R²** compara o erro quadrático com a variância em torno da média observada. A Etapa 5B melhora MAE da Etapa 4 (1,75202 ante 1,76117 MW) e tem RMSE de holdout 0,00047 MW maior. Esse resultado ilustra a sensibilidade do RMSE aos erros maiores.
- **Implantação.** A fusão de $B(z)\beta$ calcula a mesma curva por trecho. Para Occupancy a avaliação quadrática por Horner $(az+b)z+c$ precede a sigmoide. Em CCPP o polinômio é cúbico. A exportação de Occupancy aproveita somente as estatísticas temporais usadas. Em CCPP, preserva a padronização compartilhada e os especialistas. A paridade é da ordem de $3{,}33\times10^{-16}$ em Occupancy, com zero classes alteradas, e $1{,}14\times10^{-13}$ MW em CCPP. O p95 de CCPP passou de 1 ms em uma execução de três. O destino medido é computador de processo x86-64. A integração com sensores, rede e atuadores tem custo próprio.

## 6. Experimentos e limites de interpretação

Na Etapa 1 foram feitos ensaios de infraestrutura e CPU. A Etapa 2 explorou controles clássicos, MLP, árvores, destilação, diferentes visões e síntese. A Etapa 3 refinou causalidade, regras simbólicas e distância em CCPP. A Etapa 4 ampliou cobertura para 14.099 conclusões e incluiu arquiteturas neurais e bancos sintéticos. Seus 1.044 adiamentos vieram da fase C em GPU quando acabou o orçamento. A Etapa 5A recuperou 118 deles, reindexou 14.000 receitas primárias arquivadas e confirmou candidatos priorizando F1 nominal e RMSE. A Etapa 5B mediu as partições oficiais depois do congelamento.

Arquiteturas caras, dados gerados e perda física podem ajudar certas combinações. O aluno de destilação foi avaliado com controles supervisionado, sem perda física e comitê de professores. Os vencedores adotam outra composição, baseada em desempenho medido. O contexto temporal de Occupancy é potencialmente informativo, mas coleta de uma única sala, poucos dias, prevalência e luz de fundo mudam a relação entre sensores e alvo. Em CCPP, a ausência de cronologia confiável impede validar deriva temporal nessa base. O holdout aleatório mede interpolação na planta e regime fornecidos. O teste agrupado mostra a maior dificuldade de transferir para níveis de V sem exemplos.

## 7. Perguntas prováveis da banca

| Pergunta | Resposta para praticar |
| --- | --- |
| Vocês superaram o original nos dois eixos? | CCPP sim, 2,75540 MW ante 3,53760 MW. Occupancy ficou abaixo da logística nos dois UCI, 0,94856 e 0,90394 ante 0,97146 e 0,97933. Houve melhora sobre estudo complementar Etapas 3 e 4 nos dois UCI. |
| Por que manter a Etapa 5B em CCPP se a Etapa 4 teve menor RMSE de teste? | O teste mede a decisão congelada. A 5A teve menor RMSE de validação, de 2,61875 ante 2,62828 MW. Trocar após testar quebraria o protocolo. |
| Por que o menor RMSE OOF absoluto não foi entregue? | A diferença de 0,000465 MW cabe na tolerância predefinida de 0,001 MW. O escolhido teve p95 menor e melhor RMSE agrupado que aquele rival. |
| A regressão logística original é melhor em geral? | Seus arquivos UCI são a evidência externa mais favorável. A confirmação estudo complementar com treino anterior ao corte favoreceu a receita 5A. Há diferenças entre split, composição do treino e distribuição. |
| Por que F1 pode cair com AUC alta? | AUC mede ordenação global. F1 usa um único corte e sofre com erro de calibração, prevalência e diferenças de distribuição de escores por período. |
| Como provar que o sintético ajudou o vencedor? | Isolaria tudo e compararia a mesma receita e seeds com 0% versus 10%. O arquivo preservado permite comparar os dois membros completos, e as ablações históricas mostram efeitos heterogêneos. |
| Por que a sigmoide com splines continua aditiva? | O logito soma funções univariadas. A sigmoide converte essa soma em escore. O contexto temporal adiciona variáveis derivadas com significado de sensor. |
| Como se protege contra informação futura na janela? | Só há índices até o instante atual. Partições e lacunas reiniciam a janela. Um embargo reduz contato de treino e validação em minutos vizinhos. |
| O limiar viabiliza controle direto de HVAC? | Ele mede uma política de classificação em dados históricos. Para comandar atuadores é preciso medir robustez, histerese, atraso, energia e falhas em campo. |
| O que o vácuo acrescenta ao modelo? | Informa regime da condensação e orienta a vizinhança. O especialista melhora a flexibilidade quando há pontos próximos no mesmo nível. |
| E para um valor nunca visto de vácuo? | O ramo kernel usa seu preditor local geral e a tendência global. A validação agrupada quantifica a perda de desempenho sem aquele especialista. |
| Vocês provaram homocedasticidade? | A dispersão por decil varia de 2,29 a 4,00 MW. Para a defesa, mostre a variação e o gráfico. Uma inferência formal exigiria hipótese e protocolo próprios. |
| O número em ms é do sistema industrial completo? | É o p95 de CPU de uma leitura, desde sensores já recebidos até a saída, com uma thread. Aquisição, comunicação e acionamento são etapas adicionais. |
| Como verificaram o ganho de CPU? | Transformação algébrica sem ajuste, paridade com o bundle congelado em desenvolvimento e em todos os testes, e três processos por eixo com 512 consultas cada. |
| A avaliação é totalmente independente do estudo original? | Os testes oficiais já tinham sido consultados nas fases históricas. A seleção e os hashes da versão atual vieram do desenvolvimento antes de uma nova avaliação. |
| Qual seria uma evidência mais forte? | Uma coleta inédita, mantendo o modelo congelado, com vários prédios ou usinas, períodos e condições operacionais documentados. |

## Materiais de apoio

- [Resultados detalhados](reports/RESULTADOS.md)
- [Tabela histórica e metodologia](reports/COMPARATIVO.md)
- [Dashboard offline](reports/dashboard.html)
- [Notebook com saídas](notebooks/IAM_DesafioFinal_PGAD.ipynb)
- [Slides com notas e tempos](reports/IAM_DesafioFinal_Apresentacao_PGAD.pptx)
- [Receitas integrais e benchmarks](modelos/receitas-e-exportacoes.json)
