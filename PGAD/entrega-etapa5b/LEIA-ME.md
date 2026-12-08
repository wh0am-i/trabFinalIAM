# Entrega acadêmica · Etapa 5B

> Registro histórico da rodada. A seleção para apresentação e submissão consta no [relatório da entrega acadêmica](../../reports/RELATORIO_DA_ENTREGA.md).

Matheus Covre de Queiroz e Pedro Dias Sartorio · Desafio Final IAM

## Entrega e estudo

- [ZIP para o SIGAA](IAM_DesafioFinal_Dupla_MatheusCovre_PedroSartorio.zip)
- [Notebook Jupyter executado](notebooks/IAM_DesafioFinal_PGAD.ipynb)
- [PPTX com notas e tempos da dupla](reports/IAM_DesafioFinal_Apresentacao_PGAD.pptx)
- [Guia de estudo e arguição](GUIA_DE_ESTUDO.md)
- [Dashboard offline](reports/dashboard.html)
- [Comparação com o original e todas as etapas](reports/COMPARATIVO.md)
- [Resultados detalhados](reports/RESULTADOS.md)
- [Auditoria da entrega](verificacao.json)

O ZIP contém notebook, PPTX, dados e recursos relativos para reexecução em CPU. Extraia tudo na mesma pasta antes de abrir o notebook. Consulte o LEIA-ME e o arquivo de dependências incluídos no ZIP. A bancada local reexecutou o notebook a partir da extração. O guia, o dashboard e os modelos também estão disponíveis nesta pasta.

## Congelamento e implantação

O registro de 06/12/2026 às 16h51 BRT fixa receitas, manifesto, pesos e limiar. A Etapa 5B avalia os bundles congelados e verifica a paridade matemática das exportações. As métricas oficiais provêm dos bundles congelados. Os p95 de implantação provêm das exportações equivalentes.

- [Decisão de validação](modelos/decisao-validacao.json)
- [Receitas, paridade e repetições do benchmark](modelos/receitas-e-exportacoes.json)
- [Consolidação da Etapa 5A](../ETAPA5A_RESULTADOS.md)
- [Ranking de Occupancy em validação](../runs/etapa5a/ranking-occupancy.csv)
- [Ranking de CCPP em validação](../runs/etapa5a/ranking-ccpp.csv)

Os bundles pickle usam as classes Python desta árvore estudo complementar e o ambiente usado na avaliação. Os registros de confirmação e manifestos de cada eixo ficam junto aos modelos. A avaliação oficial e seus arquivos de previsão permanecem em `runs/etapa5a/<eixo>/final/`, abaixo do estudo complementar.

## Reproduzir a conferência local

Na pasta estudo complementar, com o ambiente do projeto ativo, execute:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pgad.etapa5.release evaluate
python -m pgad.etapa5.release materials
python -m pytest -q > validation/etapa5b/pytest.log
node validation/etapa5b/dashboard-qa.mjs > validation/etapa5b/dashboard-qa.json
PYTHONPATH="$PWD" python validation/etapa5b/verificar.py
```

O avaliador confere os hashes, e resultados oficiais já gravados são reaproveitados. O gerador reconstrói o notebook, o PPTX, a documentação, os gráficos, o dashboard e o ZIP da Etapa 5B. Os benchmarks e os bundles equivalentes são reutilizados como evidência dessa geração.
