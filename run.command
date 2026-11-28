#!/bin/zsh
set -e
cd -- "$(dirname -- "$0")"
.venv/bin/python mvp.py --data data --folder "${1:-data/test}" --models artifacts/optimized/models.pkl --output submissions
printf '\nReady: submissions/control_room.html\n'
