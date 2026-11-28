#!/bin/zsh
set -e
cd -- "$(dirname -- "$0")/.."
export MLFLOW_DISABLE_AGENT_HINT=1
exec .venv/bin/mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5001
