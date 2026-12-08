# Continuidade e entrega da Etapa 4

> Registro histórico da rodada. A seleção para apresentação e submissão consta no [relatório da entrega acadêmica](../reports/RELATORIO_DA_ENTREGA.md).

A busca iniciou em 06/12 às 01h35, no horário de Brasília, em uma sessão tmux independente. O corte de novos treinos está marcado para 15h30 e a janela de entrega vai até 18h. Esses horários organizam o processamento. O ZIP da Etapa 3 continua disponível na raiz do estudo complementar.

## Acompanhamento

```bash
cd /media/ssd/trabFinalIAM/PGAD
./explorar_final.sh watch
tmux attach -t pgad-etapa4
tail -f runs/etapa4/execucao.log
```

Saia do painel com Ctrl+C. Para sair do tmux com o treino em execução, use Ctrl+B e depois D. O painel lê o estado persistente, o uso de recursos, os rankings e o benchmark preliminar. A estimativa de tempo da fase vem dos tempos já medidos por fila.

## Interrupção e retomada

```bash
cd /media/ssd/trabFinalIAM/PGAD
./explorar_final.sh stop
./explorar_final.sh resume
```

Após a pausa, aguarde a sessão tmux sair antes de retomar. A retomada reconhece os folds gravados. A fila SQLite distingue completos, podados, pendentes, adiados pelo prazo e falhas. A sessão tenta até três inicializações se houver interrupção de infraestrutura. Falhas de um candidato ficam no banco e a fila segue para os demais.

## Arquivos para revisão

| Arquivo | Evidência |
|---|---|
| EXPLORACAO_FINAL.md | Auditoria, protocolo, cobertura efetiva, resultados provisórios e consolidação final |
| runs/etapa4/status.json | Estado, previsão de duração por fase e detecção de recursos |
| runs/etapa4/queue.sqlite | Receitas, falhas, pontuações por condição, fold e seed |
| runs/etapa4/&lt;eixo&gt;/folds | NPZ atômico com previsões, alvo e posição por fold |
| datasets/etapa4 | Bancos sintéticos com manifestos de origem e sementes |
| runs/etapa4/&lt;eixo&gt;/selection.json | Finalistas confirmados, seleção, fronteira e orçamentos |
| runs/etapa4/decisao.json | Congelamento global anterior à avaliação oficial |
| runs/etapa4/logistica-diagnostico.json | Logística histórica reproduzida e reajustada sob estudo complementar |
| entrega-etapa4/reports | Gráficos, relatório, PPTX e dashboard da nova entrega |
| entrega-etapa4/notebooks | Notebook executado e recursos de reprodução |
| entrega-etapa4/GUIA_DE_ESTUDO.md | Modelos vencedores, interpretação e perguntas da banca |
| entrega-etapa4/IAM_DesafioFinal_Dupla_MatheusCovre_PedroSartorio.zip | Pacote da Etapa 4, gerado após o congelamento |

## Procedimento automático

A cobertura usa os datasets fornecidos e partições internas. A busca aprofunda as famílias promissoras, refina versões de dados, avalia os ensembles OOF e testa compressão em CPU. As propostas finalistas passam por três seeds. A confirmação de Occupancy inclui quatro cortes temporais com embargo; a de CCPP inclui níveis de vácuo disjuntos. O p95 definitivo usa 512 leituras individuais, com pré-processamento, no mesmo computador.

Após os treinos, o orquestrador grava a decisão global e verifica os hashes. A avaliação oficial só começa depois disso. Um eixo com confirmação incompleta conserva a seleção da Etapa 3. O relatório apresenta as diferenças contra a Etapa 3 e contra as referências. O histórico de exposição aos testes oficiais deve permanecer explícito, assim como o contraste entre splits da logística.

Para retomar apenas o congelamento, a avaliação ou a geração de artefatos depois de interromper os treinos, use o comando a seguir. Ele preserva uma decisão já escrita. Uma segunda sessão não consegue finalizá-la enquanto o orquestrador mantém o lock.

```bash
cd /media/ssd/trabFinalIAM/PGAD
./explorar_final.sh finish
```

Confira a presença e o status em entrega-etapa4/verificacao.json antes de usar o novo ZIP. Caso a máquina tenha sido desligada, a entrega anterior está em IAM_DesafioFinal_Dupla_MatheusCovre_PedroSartorio.zip, diretamente no estudo complementar. Todos os resultados desta rodada ficam em caminhos separados do fallback.
