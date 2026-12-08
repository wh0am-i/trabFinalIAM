# Reprodução da Etapa 6

> Registro histórico da rodada. A seleção para apresentação e submissão consta no [relatório da entrega acadêmica](../../reports/RELATORIO_DA_ENTREGA.md).

## Reexecutar o notebook acadêmico

Extraia o ZIP. Com Python 3.12, instale as versões fixadas em requirements-notebook.txt, selecione o kernel desse ambiente no Jupyter e execute todas as células. A pasta recursos contém dados locais, predições OOF e oficiais arquivadas e o código leve de partição e features. O notebook recalcula controles clássicos e MLP e reconstrói os resultados arquivados. A execução funciona sem rede e GPU.

## Materiais e verificação na árvore estudo complementar

Use a partir do estudo complementar com o ambiente local e resultados já congelados. Preserve a estrutura de runs e as fontes originais da raiz, necessárias aos dados, às referências e aos gráficos históricos.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv-2070/bin/python -m materiais.entrega_final
.venv-2070/bin/python -m pytest -q
```

## Proveniência e inferência

O treinamento usa o orquestrador da Etapa 5, a fila SQLite, os mesmos folds e seeds, os limites de horário e as receitas no estudo complementar/etapa6/. A execução foi registrada em runs/etapa6/execucao.log. Para estudar a busca, consulte os rankings e a fila. O recolhimento de evidências aceita os artefatos existentes sem reiniciar a busca.

Os modelos serializados em modelos/ usam as classes desta árvore estudo complementar. A receita integral, o manifesto, as versões e o hash do congelado acompanham cada eixo. O arquivo de implantação é a exportação equivalente. As versões 5B retidas usam o mesmo bundle validado anteriormente. A comparação de memória separa RSS de runtime e tamanho serializado.

- [Decisão antes da avaliação](modelos/decisao-validacao.json)
- [Receitas, confirmações e paridade](modelos/perfis-e-paridade.json)
- [Resultados consolidados da fila](../runs/etapa6/consolidado.json)
- [Hashes e ambiente da consolidação](../runs/etapa6/proveniencia.json)
- [Ranking Occupancy](../runs/etapa6/ranking-occupancy.csv)
- [Ranking CCPP](../runs/etapa6/ranking-ccpp.csv)
