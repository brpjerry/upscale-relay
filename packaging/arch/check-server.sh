#!/usr/bin/env bash
set -euo pipefail

runtime_dir="$(mktemp -d)"
trap 'rm -rf "$runtime_dir"' EXIT
chmod 0700 "$runtime_dir"
export XDG_RUNTIME_DIR="$runtime_dir"

relay-server --help >/dev/null
upscale-cli --help >/dev/null
python -I /repo/smoke_server.py "$@"
