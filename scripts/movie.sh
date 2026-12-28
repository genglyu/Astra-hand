#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/python scripts/export.py
export SPP="${SPP:-32}"
export SCALE=100
.cache/cycles/bin/python scripts/studio.py charge $(seq 0 517) >.cache/render-charge.log 2>&1
.cache/cycles/bin/python scripts/studio.py flip $(seq 0 288) >.cache/render-flip.log 2>&1
.venv/bin/python scripts/movie.py
