#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/.mpl"
export TMPDIR="$PWD/validation"
case "${1:-start}" in
  start|resume)
    tmux has-session -t pgad-etapa4 2>/dev/null && exit 0
    mkdir -p runs/etapa4
    tmux new-session -d -s pgad-etapa4 -c "$PWD" './explorar_final.sh _run'
    tmux list-sessions -F '#S' | awk '$0=="pgad-etapa4"'
    ;;
  _run)
    touch runs/etapa4/execucao.log
    tail -n 15 -F runs/etapa4/execucao.log &
    monitor_pid=$!
    trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT
    for attempt in 1 2 3; do
      if .venv-2070/bin/python -u -m pgad.last.run run --until 2026-12-06T15:30:00-03:00 --delivery 2026-12-06T18:00:00-03:00 >> runs/etapa4/execucao.log 2>&1; then
        exit 0
      fi
      echo "Falha na tentativa $attempt. Retomando a partir dos folds gravados." >> runs/etapa4/execucao.log
      sleep 3
    done
    exit 1
    ;;
  watch|stop|finish)
    .venv-2070/bin/python -u -m pgad.last.run "$1"
    ;;
  *)
    echo 'Uso: explorar_final.sh start|resume|watch|stop|finish' >&2
    exit 2
    ;;
esac
