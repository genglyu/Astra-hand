#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl
export LP_NUM_THREADS="${LP_NUM_THREADS:-1}"
export __EGL_VENDOR_LIBRARY_FILENAMES="${__EGL_VENDOR_LIBRARY_FILENAMES:-/usr/share/glvnd/egl_vendor.d/50_mesa.json}"
folder=${OUT:-outputs/v5}/sweep
case "${1:-all}" in
    planned|sensor) arms=("$1") ;;
    all) arms=(planned sensor) ;;
    *) echo "usage: research/pen/sweep.sh [all|planned|sensor]" >&2; exit 2 ;;
esac
.venv/bin/python scripts/desk_sweep.py --out "$folder/cases.json"
for arm in "${arms[@]}"; do
    args=()
    if [[ "$arm" == sensor ]]; then args+=(--stop); fi
    .venv/bin/python scripts/desk_trial.py --jobs 1 --cases "$folder/cases.json" \
        --seed 39103381 --isolated-planner --grip-seed 39103383 --edge-guard \
        --record 1 --landing-audit --sense models/turn_sense.npz --out "$folder/$arm" "${args[@]}"
    .venv/bin/python scripts/hand_audit.py "$folder/$arm"
done
