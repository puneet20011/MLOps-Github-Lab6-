#!/usr/bin/env bash
# Run the whole lab: make batches -> train -> monitor -> fill the dashboard workspace.
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate
export PYTHONWARNINGS=ignore
python -m src.simulate
python -m src.train
python -m src.monitor
python -m src.dashboard
