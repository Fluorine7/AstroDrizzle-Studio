#!/bin/zsh
DIR="$(cd "$(dirname "$0")" && pwd)"
if [[ -x "$DIR/.venv/bin/python" ]]; then
    exec "$DIR/.venv/bin/python" "$DIR/main.py" "$@"
fi
exec /opt/homebrew/bin/python3.14 "$DIR/main.py" "$@"
