# Acervo dos experimentos complementares

> Registro histórico da rodada. A seleção para apresentação e submissão consta no [relatório da entrega acadêmica](../reports/RELATORIO_DA_ENTREGA.md).

## Registro histórico da etapa 6

Os artefatos produzidos nessa rodada estão em [entrega-final](entrega-final/README.md). O [roadmap](ROADMAP.md) descreve a trajetória completa. A [Etapa 5B](entrega-etapa5b/LEIA-ME.md) permanece disponível como fallback. As seções históricas seguintes registram a infraestrutura e a entrega da Etapa 3.

Matheus Covre de Queiroz e Pedro Dias Sartorio  
Desafio Final de Introdução ao Aprendizado de Máquina · Engenharia Mecatrônica

O projeto compara classificadores de ocupação para luz e HVAC e estimadores de potência líquida da usina CCPP. A destilação usa professores treinados em partições internas e uma cabeça auxiliar que estima uma grandeza derivada dos sensores. Os experimentos comparam a proposta com modelos clássicos, redes e comitês e medem o custo de implantação em CPU.

## Entrega

- [Pacote SIGAA](IAM_DesafioFinal_Dupla_MatheusCovre_PedroSartorio.zip)
- [Notebook executado](notebooks/IAM_DesafioFinal_PGAD.ipynb) com os dados e resultados em `notebooks/recursos`
- [Apresentação da dupla](reports/IAM_DesafioFinal_Apresentacao_PGAD.pptx) com notas para 15 minutos e slides de arguição
- [Dashboard local](reports/dashboard.html) com filtros por eixo, regime, rodada e família
- [Resultados, ablações e benchmarks](reports/RESULTADOS.md)
- [Decisão anterior aos testes](runs/decisao-final.json)

## Resultados finais

| Partição | Modelo congelado | Referência reajustada |
|---|---:|---:|
| Occupancy · blocos reservados, F1 | 0,96176 | 0,98563 |
| Occupancy · oficial anterior, F1 | 0,93542 | 0,91111 |
| Occupancy · oficial posterior, F1 | 0,87650 | 0,77756 |
| CCPP · holdout, RMSE em MW | 2,78055 | 3,53336 |

A mistura causal de Occupancy confirmou F1 OOF de 0,99364 e mediu p95 de 2,160 ms. No oficial posterior, o recall foi 80,19% e houve 406 falsos negativos. Em CCPP, os especialistas por vácuo confirmaram RMSE OOF de 2,69001 MW e obtiveram MAE de 1,78983 MW e R² de 0,97369 no holdout. Seu p95 foi de 2,196 ms. Em validação com níveis de vácuo disjuntos, o RMSE do especialista foi 4,685 MW, frente a 4,436 MW do comitê anterior. Esse diagnóstico delimita a transferência para novos níveis de operação.

## Ambiente e correções

A RTX 2070 Super de 8 GiB usou PyTorch 2.5.1+cu124 com Python 3.12. O diagnóstico CUDA, as versões instaladas, os resultados de pytest, os logs de smoke, as amostras de VRAM e os tempos estão em `validation/`. A rodada ampla usou **FP32, batch 256, limite de 60% para o alocador, zero workers de DataLoader e um processo CUDA por vez**. O laço mantém os tensores na GPU quando sua soma cabe em 64 MiB e volta a iterar em lotes de host para conjuntos maiores ou configurações com workers. O AdamW usa o caminho fundido em CUDA.

A primeira execução com todos os dados revelou que o prefixo interno de 65% do primeiro fold temporal de Occupancy continha apenas a classe vazia. O corte interno da destilação e do stacking agora avança dentro do treino, se necessário, até haver exemplos das duas classes antes do embargo. Procura pelo menos 32 por classe e preserva no mínimo uma linha para o trecho interno reservado. O procedimento usa somente o treino do fold. O ajuste passou por teste de regressão e por ajuste real de stacking e estudo complementar na RTX, no primeiro fold. Foram reaproveitados os 470 checkpoints de famílias que não passam por esse corte. A tentativa anterior e a migração estão em `runs/etapa2-base-antes-corte/` e `validation/2070-migracao-checkpoints.log`.

## Dados e proteção das partições

- **Occupancy, UCI 357.** Blocos de 120 leituras com estratificação pela prevalência, 30 observações de exclusão nas fronteiras e 5.713 linhas de desenvolvimento. Cinco folds progressivos e embargo de 30 observações. Janelas reiniciam nas fronteiras ou em lacunas acima de 90 s. A métrica primária é F1 a 0,5 sobre OOF, inclusive no fold que contém apenas sala vazia. O custo relativo aplicado ao corte operacional é `(FP + 3 × FN) / n`.
- **CCPP, UCI 294.** Primeira aba, deduplicação de 41 linhas, 7.621 observações de desenvolvimento e 1.906 de holdout. K-Fold de cinco partições embaralhadas fixas. A métrica primária é RMSE em MW sobre OOF.
- Escaladores, geradores e modelos ajustam-se no treino de cada fold. Todas as linhas geradas partem dos dados fornecidos e dos respectivos treinos. Janelas temporais usam as sequências reais.
- Os modelos e o corte de ocupação foram selecionados com resultados de desenvolvimento. A avaliação de cada teste aplica o modelo congelado. Os hiperparâmetros originais são referências históricas. O trabalho anterior já havia consultado os arquivos oficiais de Occupancy e o holdout CCPP. A nova divisão por blocos também reaproveita minutos da pesquisa original.

Dados CC BY 4.0, com fontes e hashes em [fontes.json](../data/01_raw/fontes.json). [Occupancy, DOI 10.24432/C5X01N](https://doi.org/10.24432/C5X01N) · [CCPP, DOI 10.24432/C5002N](https://doi.org/10.24432/C5002N)

## Reprodução

Execute a partir do estudo complementar. O ambiente local usa os dados já fornecidos pela raiz.

```bash
python3.12 -m venv .venv-2070
source .venv-2070/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt nbclient ipykernel nbformat python-pptx
python -m pip check
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q
python medir_execucao.py 2070-smoke develop --profile smoke --config config/check-gpu.json --run smoke-2070
python medir_execucao.py etapa2-base-occupancy develop --task occupancy --profile standard --config config/etapa2-base.json --run etapa2-base
python medir_execucao.py etapa2-base-ccpp develop --task ccpp --profile standard --config config/etapa2-base.json --run etapa2-base
```

### Leitura das evidências

Cada busca armazena a configuração e os hashes em `manifest.json`, as propostas e estados em `optuna.db` e as previsões por fold em `folds/`. Os rankings e controles pareados estão em `leaderboard.json` e `confirmation/`. A seleção considera a métrica primária de validação. Pareto considera perda, p95 e tamanho serializado. Os benchmarks comparáveis do congelado e do legado usam 512 leituras individuais em processos separados, cada um com uma thread no Xeon E5-2697 v3. As medidas representam inferência com sensores brutos no computador de processo ensaiado.

A confirmação repete seeds nas mesmas divisões. O desvio padrão caracteriza variabilidade do ajuste. O teste por blocos e os dois períodos oficiais fornecem estimativas distintas em Occupancy. O CCPP mede interpolação de condições de plena carga na mesma usina. As perturbações de validação são cenários simulados. CLP e microcontrolador requerem portabilidade e medição no equipamento alvo.

### Refinamento, avaliação e pacote

As configurações em `config/etapa2-refino-occupancy.json` e `config/etapa2-refino-ccpp.json` partem das melhores famílias confirmadas no desenvolvimento. A [análise intermediária](validation/etapa2-analise-intermediaria.md) registra os motivos e controles. Três seeds (42, 137 e 913) confirmam as receitas nos mesmos folds. A reaplicação dos checkpoints verifica ambiente, partições, configuração de ajuste e estresse. O cache só é consumido pela mesma receita, seed e fold.

```bash
for eixo in occupancy ccpp; do
  python reusar_folds.py --task "$eixo" --from-run etapa2-base --run etapa2-refino --config "config/etapa2-refino-$eixo.json"
  python medir_execucao.py "etapa2-refino-$eixo" develop --task "$eixo" --profile unrestricted --config "config/etapa2-refino-$eixo.json" --run etapa2-refino
done
```

O segundo refinamento de Occupancy concentra-se nas quatro famílias de boosting e comitê com dados reais. A estabilidade em três seeds e o custo individual guiam essa comparação.

```bash
python reusar_folds.py --task occupancy --from-run etapa2-refino --run etapa2-refino2 --config config/etapa2-refino2-occupancy.json
python medir_execucao.py etapa2-refino2-occupancy develop --task occupancy --profile unrestricted --config config/etapa2-refino2-occupancy.json --run etapa2-refino2
```

### Etapa 3

A Etapa 3 reaproveita previsões OOF e reexecuta apenas os folds ausentes de receitas idênticas. Occupancy compara regras de iluminância com contexto, XGBoost causal, misturas e versões sintéticas pareadas nas visões instantâneas. CCPP compara boosting, kernel ridge denso ajustado na RTX 2070 Super, regressão local com distância anisotrópica, tendência residual e especialistas por nível de vácuo. A busca adicional usa as mesmas partições da Etapa 2 e registra as grades em `config/etapa3/`. Os logs por subrodada ficam em `validation/etapa3-*.log`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for rodada in triagem refino versoes; do
  python -m pgad.advanced.screen occupancy "config/etapa3/occupancy-$rodada.json" --jobs 6
done
for rodada in triagem metrica especialistas combinacoes arvores; do
  python -m pgad.advanced.screen ccpp "config/etapa3/ccpp-$rodada.json" --jobs 8
done
python -m pgad.advanced.screen ccpp config/etapa3/ccpp-kernels.json --jobs 1 --device cuda
python -m pgad.advanced.finalists occupancy
python -m pgad.advanced.finalists ccpp
python -m pgad.advanced.robustness
```

A triagem usa a seed 42. A confirmação retém até três receitas de pontuação distinta por família, além de comparadores reutilizados e controles pareados. Em CCPP, a confirmação concentrou-se nas famílias a até 0,14 MW da melhor triagem. As demais permanecem no histórico de triagem. O corte operacional usa OOF da seed 42. A análise agrupada reserva níveis inteiros de vácuo em validação de desenvolvimento e mede a sensibilidade a novos níveis. A seleção primária usa os folds originais. Os resultados incluem todas as partições e os casos em que a referência reajustada é mais precisa.

A comparação entre rodadas usa o mesmo protocolo de validação. A decisão anterior à avaliação, com hash de manifesto e do bundle, consta em `runs/decisao-final.json`. Para uma reprodução em outra cópia do projeto, use `comparar_final.py seal` com os runs escolhidos e os critérios documentados. Em seguida, execute `python -m pgad references` para cada eixo no respectivo run congelado, com os parâmetros de execução do manifesto. Use `python comparar_final.py evaluate` para a avaliação e o benchmark pareados. As referências reajustam as seis configurações arquivadas nos folds atuais. Para a comparação no teste, usam-se os vencedores publicados MLP e Random Forest, com os modelos reestimados e o corte de Occupancy calibrado em OOF.

Execute `python gerar_materiais.py build`, `python gerar_materiais.py execute` e `python gerar_materiais.py zip` sobre a decisão e os resultados completos. O ZIP inclui código leve, resultados e CSVs locais para o notebook. Para executar o notebook fora da árvore estudo complementar, extraia-o com o diretório `recursos` ao lado e use as dependências em `requirements-notebook.txt`.
