#!/bin/zsh
DIR="$(cd "$(dirname "$0")" && pwd)"
exec /opt/homebrew/bin/python3.14 "$DIR/main.py" "$@"
