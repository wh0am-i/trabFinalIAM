#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/.mpl" TMPDIR="$PWD/validation"
case "${1:-start}" in
  start|resume)
    tmux has-session -t pgad-etapa5a 2>/dev/null && exit 0
    mkdir -p runs/etapa5a
    tmux new-session -d -s pgad-etapa5a -c "$PWD" './explorar_etapa5a.sh _run'
    ;;
  _run)
    touch runs/etapa5a/execucao.log
    tail -n 20 -F runs/etapa5a/execucao.log &
    tail_pid=$!
    trap 'kill "$tail_pid" 2>/dev/null || true' EXIT
    for retry in 1 2 3; do
      if .venv-2070/bin/python -u -m pgad.etapa5.search run >>runs/etapa5a/execucao.log 2>&1; then
        exit 0
      fi
      sleep 2
    done
    exit 1
    ;;
  watch)
    watch -n 8 'cat runs/etapa5a/status.json; tail -12 runs/etapa5a/execucao.log'
    ;;
  stop)
    pid=$(cat runs/etapa5a/pid)
    if ps -p "$pid" -o args= | rg -q 'pgad.etapa5.search run'; then
      kill -TERM "$pid"
    fi
    ;;
  consolidate)
    .venv-2070/bin/python -u -m pgad.etapa5.search consolidate
    ;;
  *)
    exit 2
    ;;
esac
