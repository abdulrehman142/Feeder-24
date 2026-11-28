#!/bin/zsh
set -e
cd -- "$(dirname -- "$0")/.."
export DVC_SITE_CACHE_DIR="$PWD/.dvc/site-cache"
exec .venv/bin/dvc "$@"
