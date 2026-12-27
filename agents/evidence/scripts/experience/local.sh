#!/bin/bash
set -eu
dir="$(cd "$(dirname "$0")" && pwd -P)"
base="${LIQUID_ARCHIVE:-$HOME/Documents/Codex/2026-12-26}"
chat="${LIQUID_CHAT:-$base/new-chat-3/outputs/LiquidChat}"
source "$chat/env.sh"
export PYTHONPATH="$chat:$PYTHONPATH"
cd "$dir"
exec "$PY" -B "$@"
