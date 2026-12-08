# Resultados oficiais e evolução por etapa

> Registro histórico da rodada. A seleção para apresentação e submissão consta no [relatório da entrega acadêmica](../../../reports/RELATORIO_DA_ENTREGA.md).

## Comparação com o projeto original arquivado

Occupancy registrou F1 **0,96087** e **0,89267**. As diferenças frente à logística original são **-1,06** e **-8,67 p.p.** Frente à Etapa 5B, são **1,23** e **-1,13 p.p.**, respectivamente.

CCPP registrou **2,75880 MW** frente a **3,53760 MW** publicados para Random Forest, uma redução de **22,01%** na mesma partição. A Etapa 4 registrou 2,75493 MW e a Etapa 5B registrou 2,75540 MW. A receita atual foi escolhida na Etapa 6 pelo protocolo interno.

## Cronologia das métricas

As primeiras quatro colunas descrevem desenvolvimento. As quatro seguintes contêm avaliação congelada. OOF designa previsões feitas fora do fold de treinamento.

| Etapa / modelo | F1 de validação | Protocolo Occupancy | RMSE OOF (MW) | F1 blocos reservados | F1 UCI anterior | F1 UCI posterior | RMSE holdout (MW) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Original · logística / Random Forest | 0,97429 | CV histórica por linha | 3,51280 | — | 0,97146 | 0,97933 | 3,53760 |
| Etapa 1 · infraestrutura e smokes | — | Sem ranking comparável | — | — | — | — | — |
| Etapa 2 · base | 0,99140 | F1 OOF a 0,5 · duas seeds | 3,13475 | — | — | — | — |
| Etapa 2 · refino | 0,99088 | F1 OOF a 0,5 · três seeds | 3,05980 | — | — | — | — |
| Etapa 2 · segundo refino | 0,99088 | F1 OOF a 0,5 · três seeds | — | — | — | — | — |
| Etapa 3 | 0,99364 | F1 OOF a 0,5 | 2,69001 | 0,96176 | 0,93542 | 0,87650 | 2,78055 |
| Etapa 4 | 0,97422 | F1 ponderado por cenários¹ | 2,62828 | 0,98563 | 0,93299 | 0,82583 | 2,75493 |
| Etapa 5A · seleção | 0,99441 | F1 nominal · nota 80/20 | 2,61875 | — | — | — | — |
| Etapa 5B · avaliação | 0,99441 | Validação congelada em 5A | 2,61875 | 0,98417 | 0,94856 | 0,90394 | 2,75540 |
| Etapa 6 · entrega final | 0,99267 | F1 nominal principal · confirmação robusta | 2,61677 | 0,98422 | 0,96087 | 0,89267 | 2,75880 |

¹ O F1 da Etapa 4 é ponderado por cenários. Na Etapa 5A/5B aparece a nota nominal 80/20. Na Etapa 6 aparece o F1 nominal principal. O resultado robusto separado é apresentado em RESULTADOS.md.

O teste interno por linha do original é diferente dos Blocos temporais. No original, a MLP atingiu F1 0,98571 no teste interno, 0,92331 no UCI anterior e 0,92151 no posterior. A logística obteve 0,96919 no teste interno e liderou a coluna externa original. Os arquivos UCI são os mesmos nas linhas oficiais da tabela, e as receitas foram ajustadas sob protocolos distintos.

A referência provém da apresentação e dos CSVs originais preservados na raiz. 
[PPTX original](../../../backups/Apresentacao_original_23_slides.pptx) · [Occupancy original](../../../data/08_reporting/eixo_a_metrics.csv) · [CCPP original](../../../data/08_reporting/eixo_b_metrics.csv)
