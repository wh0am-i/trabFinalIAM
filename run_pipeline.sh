#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

VENV_BIN="/home/matheus-covre-de-queiroz/meus_projetos_IA/.venv/bin"
export PYTHONPATH="$DIR/src:${PYTHONPATH:-}"

echo "🚀 Iniciando pipeline Kedro + Optuna + MLflow (Desafio Final IAM)..."
"$VENV_BIN/kedro" run "$@"
echo "✅ Pipeline concluído! Para abrir a UI do MLflow:"
echo "   cd ~/meus_projetos_IA/mlflow && make serve"

