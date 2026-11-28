#!/bin/zsh
set -e
export PATH="/usr/local/bin:/opt/homebrew/bin:$PATH"
cd -- "$(dirname -- "$0")"
if [[ ! -x .venv/bin/python ]]; then
  python3 -m venv .venv
  .venv/bin/python -m pip install -r requirements-lock.txt
fi
if ! .venv/bin/python -c "import feeder24" >/dev/null 2>&1; then
  .venv/bin/python -m pip install --no-deps -e .
fi
.venv/bin/python scripts/start_app.py --open
