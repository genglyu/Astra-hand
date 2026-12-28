#!/usr/bin/env bash
# One paired sample, two predeclared policies. No postselection on reach.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl
export LP_NUM_THREADS="${LP_NUM_THREADS:-1}"
export __EGL_VENDOR_LIBRARY_FILENAMES="${__EGL_VENDOR_LIBRARY_FILENAMES:-/usr/share/glvnd/egl_vendor.d/50_mesa.json}"
folder=${OUT:-outputs/v5}/corners
.venv/bin/python scripts/pick_corner.py --out "$folder/cases.json"
for arm in base guard; do
    args=()
    if [[ "$arm" == guard ]]; then args+=(--edge-guard); fi
    .venv/bin/python scripts/pick_check.py --jobs 1 --seed 39102737 --for-transfer \
        --slide --record 1 --out "$folder/$arm" --cases "$folder/cases.json" "${args[@]}"
    .venv/bin/python scripts/hand_audit.py "$folder/$arm"
done
