#!/usr/bin/env bash
set -euo pipefail

runtime_dir="$(mktemp -d)"
trap 'rm -rf "$runtime_dir"' EXIT
chmod 0700 "$runtime_dir"
export XDG_RUNTIME_DIR="$runtime_dir"

relay-server --help >/dev/null
upscale-cli --help >/dev/null

if command -v relay-client >/dev/null 2>&1; then
  python -I /repo/smoke_server.py --with-client
else
  python -I /repo/smoke_server.py
fi
