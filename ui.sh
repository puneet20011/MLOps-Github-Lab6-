#!/usr/bin/env bash
# Open the Evidently monitoring UI on the local workspace.
# Port 8001 (not the default 8000) to avoid clashing with other local servers.
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate
evidently ui --workspace workspace --port "${PORT:-8001}"
