#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 MPLCONFIGDIR="$PWD/.mpl" TMPDIR="$PWD/validation"

case "${1:-start}" in
    start)
        mkdir -p runs/etapa6 validation/etapa6
        if [[ ! -f runs/etapa6/decisao-validacao.json ]] &&
            ! tmux has-session -t pgad-etapa6 2>/dev/null; then
            tmux new-session -d -s pgad-etapa6 -c "$PWD" 'bash explorar_etapa6.sh _search'
        fi
        if ! tmux has-session -t pgad-entrega-final 2>/dev/null; then
            tmux new-session -d -s pgad-entrega-final -c "$PWD" 'bash explorar_etapa6.sh _materials'
        fi
        ;;
    _search)
        exec .venv-2070/bin/python -m pgad.etapa6.search >> runs/etapa6/execucao.log 2>&1
        ;;
    _materials)
        deadline=$(date -d '2026-12-06 20:22:00 -0300' +%s)
        until jq -e '.phase == "concluido"' runs/etapa6/status.json >/dev/null 2>&1; do
            if [[ -f runs/etapa6/metricas-oficiais.json && -f runs/etapa6/consolidado.json ]] &&
                ! tmux has-session -t pgad-etapa6 2>/dev/null; then
                break
            fi
            if (( $(date +%s) >= deadline )); then
                printf '%s\n' 'A consolidação não chegou antes da janela de montagem.' >> validation/etapa6/materiais.log
                exit 1
            fi
            sleep 5
        done
        exec .venv-2070/bin/python -m materiais.entrega_final > validation/etapa6/materiais.log 2>&1
        ;;
    *)
        exit 2
        ;;
esac
