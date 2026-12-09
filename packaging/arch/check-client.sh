#!/usr/bin/env bash
set -euo pipefail

runtime_dir="$(mktemp -d)"
trap 'rm -rf "$runtime_dir"' EXIT
chmod 0700 "$runtime_dir"
export XDG_RUNTIME_DIR="$runtime_dir"

relay-client --help >/dev/null
relay-desktop --help >/dev/null
python -I /repo/smoke.py
test -f /usr/share/applications/upscale-relay-client.desktop
test -f /usr/share/icons/hicolor/scalable/apps/upscale-relay.svg
test ! -e /usr/bin/relay-server
test ! -e /usr/bin/relay-server-gui
test ! -e /usr/bin/upscale-cli
