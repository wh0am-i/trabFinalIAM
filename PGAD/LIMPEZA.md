# Auditoria de organização do estudo complementar

Foram recuperados **96.77 MiB** em blocos alocados de arquivos. Foram removidos 1,566 itens de cache e teste e deduplicados 3,637 checkpoints com conteúdo idêntico. O inventário encontrou 167,102 checkpoints elegíveis para verificação. As contagens de armazenamento correspondem aos inodes de arquivo, medidos antes da liberação.

## Remoções verificadas

| Caminho | Arquivos | MiB | Motivo |
| --- | ---: | ---: | --- |
| `.pytest_cache` | 4 | 0.020 | Cache de execução, compilação ou testes regenerável |
| `__pycache__` | 5 | 0.039 | Cache de execução, compilação ou testes regenerável |
| `validation/pytest-work` | 150 | 0.660 | Cache de execução, compilação ou testes regenerável |
| `pgad/__pycache__` | 14 | 0.152 | Cache de execução, compilação ou testes regenerável |
| `pgad/advanced/__pycache__` | 12 | 0.102 | Cache de execução, compilação ou testes regenerável |
| `pgad/etapa5/__pycache__` | 6 | 0.121 | Cache de execução, compilação ou testes regenerável |
| `pgad/etapa6/__pycache__` | 5 | 0.070 | Cache de execução, compilação ou testes regenerável |
| `pgad/last/__pycache__` | 11 | 0.176 | Cache de execução, compilação ou testes regenerável |
| `materiais/__pycache__` | 12 | 0.289 | Cache de execução, compilação ou testes regenerável |
| `tests/__pycache__` | 3 | 0.066 | Cache de execução, compilação ou testes regenerável |
| `validation/etapa3-render/profile` | 49 | 0.340 | Cache de execução, compilação ou testes regenerável |
| `validation/etapa3-browser/profile` | 139 | 3.230 | Cache de execução, compilação ou testes regenerável |
| `validation/etapa4-auditoria/browser/profile` | 139 | 3.230 | Cache de execução, compilação ou testes regenerável |
| `validation/etapa5b/browser/profile` | 179 | 3.352 | Cache de execução, compilação ou testes regenerável |
| `validation/etapa5b/browser/execucao-ct7av7/profile` | 139 | 3.230 | Cache de execução, compilação ou testes regenerável |
| `validation/tmp09ncvh_2` | 2 | 0.008 | Cache de execução, compilação ou testes regenerável |
| `validation/tmp13tv5mbk` | 2 | 0.008 | Cache de execução, compilação ou testes regenerável |
| `validation/tmp1o4yo3j8` | 2 | 0.008 | Cache de execução, compilação ou testes regenerável |
| `validation/tmp_bs3w54r` | 2 | 0.008 | Cache de execução, compilação ou testes regenerável |
| `validation/tmph6s9kh73` | 2 | 0.008 | Cache de execução, compilação ou testes regenerável |
| `validation/tmphjlr9b79` | 2 | 0.008 | Cache de execução, compilação ou testes regenerável |
| `validation/tmphp6mm_se` | 2 | 0.008 | Cache de execução, compilação ou testes regenerável |
| `validation/tmpj7y6u7z4` | 2 | 0.008 | Cache de execução, compilação ou testes regenerável |
| `validation/tmpjdxwp2je` | 2 | 0.008 | Cache de execução, compilação ou testes regenerável |
| `validation/tmpjgqmt85d` | 2 | 0.008 | Cache de execução, compilação ou testes regenerável |
| `validation/tmpk_vp_ehu` | 2 | 0.008 | Cache de execução, compilação ou testes regenerável |
| `validation/tmpla8n8nmo` | 2 | 0.008 | Cache de execução, compilação ou testes regenerável |
| `validation/tmpok2kggvx` | 2 | 0.008 | Cache de execução, compilação ou testes regenerável |
| `validation/tmpq8bhhs__` | 2 | 0.008 | Cache de execução, compilação ou testes regenerável |
| `validation/tmpx5hibm25` | 2 | 0.008 | Cache de execução, compilação ou testes regenerável |
| `validation/tmpx_ueiqed` | 2 | 0.008 | Cache de execução, compilação ou testes regenerável |
| `validation/etapa6/testes-temporarios` | 150 | 0.660 | Cache de execução, compilação ou testes regenerável |
| `validation/etapa6/__pycache__` | 2 | 0.035 | Cache de execução, compilação ou testes regenerável |
| `validation/etapa6/render-final/profile` | 49 | 0.340 | Cache de execução, compilação ou testes regenerável |
| `validation/etapa6/original/profile` | 49 | 0.340 | Cache de execução, compilação ou testes regenerável |
| `validation/etapa6/browser/execucao-OfCLhp/profile` | 139 | 3.230 | Cache de execução, compilação ou testes regenerável |
| `validation/etapa6/browser/execucao-LIIgcF/profile` | 139 | 3.230 | Cache de execução, compilação ou testes regenerável |
| `validation/etapa6/browser/execucao-c0G92O/profile` | 139 | 3.230 | Cache de execução, compilação ou testes regenerável |

Os temporários tmp* removidos continham apenas módulos de transporte gerados pelo PyTorch. Nos navegadores, foram removidos os perfis transitórios. Capturas, CSVs, scripts de auditoria e logs de validação permaneceram. Os registros de testes continuam em validation/.

## Arquivo histórico

| Local compatível | Arquivo preservado | Arquivos |
| --- | --- | ---: |
| `validation/etapa4-materiais-smoke` | `arquivo/validacao-historica/etapa4-materiais-smoke` | 48 |
| `validation/etapa4-fases-smoke` | `arquivo/validacao-historica/etapa4-fases-smoke` | 3 |
| `validation/etapa5a-consolidacao-smoke` | `arquivo/validacao-historica/etapa5a-consolidacao-smoke` | 22 |

Os caminhos anteriores continuam resolvendo por links relativos. As saídas de smoke foram arquivadas para separar evidência prévia de materiais ativos. Os conteúdos permaneceram acessíveis para reprodução e comparação.

## Checkpoints e dependências

A deduplicação se restringiu a NPZ de folds encerrados das Etapas 2 a 5A, em arquivos sem links prévios. Foi conferida a igualdade de tamanho, modo, proprietário, SHA-256 e bytes antes da substituição atômica por hardlink no mesmo volume. Os dois nomes e a leitura por hash permanecem. Os gravadores de checkpoint usam substituição atômica. SQLite, fontes, configurações, seeds, manifestos, modelos, rankings, análises negativas, datasets e OOF de conteúdo distinto permanecem nos locais originais. Os diretórios de entrega anteriores e a venv foram excluídos desse procedimento.

O ZIP SIGAA contém o notebook, o PPTX e os recursos necessários à reexecução. A árvore de pesquisa continua fora do pacote. A conferência posterior compara hashes da raiz e fallbacks, verifica links de datasets e folds, executa os testes e reabre o pacote acadêmico extraído.

- [Inventário de remoções, arquivamentos e checkpoints idênticos](validation/etapa6/inventario-limpeza.csv)
- [Busca de referências no código e na documentação](validation/etapa6/referencias-limpeza.txt)
- [Contagens e espaço em bytes](validation/etapa6/limpeza.json)
- [Reprodução](entrega-final/REPRODUCAO.md)
