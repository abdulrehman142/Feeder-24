#!/bin/zsh
set -e
cd -- "$(dirname -- "$0")"
printf 'Control room: http://127.0.0.1:8765/submissions/control_room.html\n'
exec .venv/bin/python -m http.server 8765 --bind 127.0.0.1
