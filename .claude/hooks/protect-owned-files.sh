#!/usr/bin/env bash
# PreToolUse hook for Edit and Write: block changes to the files Leo writes himself.
# Matches on the path suffix so it also covers git worktrees, and ignores case
# because the default macOS filesystem does.
# Any failure here (e.g. no jq) blocks too: see "onFailure" in settings.json.
set -euo pipefail

path="$(jq -r '.tool_input.file_path // empty | ascii_downcase')"

case "$path" in
    */src/t2s/model.py | */src/t2s/train.py)
        echo "Blocked: src/t2s/model.py and src/t2s/train.py are Leo's files. Agents never edit them; write tests against them instead." >&2
        exit 2
        ;;
esac
