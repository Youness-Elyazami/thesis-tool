#!/bin/sh
# First run on Linux or macOS: install uv if missing, build .venv, add the
# desktop shortcut and start STAT. Safe to run again.
set -eu
cd "$(dirname "$0")"

# Where uv's installer puts it; a new shell may not list that folder yet.
PATH="$PATH:$HOME/.local/bin"
if ! command -v uv >/dev/null 2>&1; then
    echo "Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
if ! command -v uv >/dev/null 2>&1; then
    echo "uv could not be installed; see https://docs.astral.sh/uv/" >&2
    exit 1
fi

uv sync
uv run python scripts/install_desktop_entry.py
exec uv run stat-app "$@"
