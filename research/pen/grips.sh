#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl
export LP_NUM_THREADS="${LP_NUM_THREADS:-1}"
export __EGL_VENDOR_LIBRARY_FILENAMES="${__EGL_VENDOR_LIBRARY_FILENAMES:-/usr/share/glvnd/egl_vendor.d/50_mesa.json}"
folder=${OUT:-outputs/v5}/grips
case "${1:-all}" in
    nominal|random) arms=("$1") ;;
    all) arms=(nominal random) ;;
    *) echo "usage: research/pen/grips.sh [all|nominal|random]" >&2; exit 2 ;;
esac
for arm in "${arms[@]}"; do
    args=()
    if [[ "$arm" == random ]]; then args+=(--grip-seed 39102854); fi
    .venv/bin/python scripts/desk_trial.py --jobs 1 --groups opposite=24,mixed=24 \
        --seed 39102853 --isolated-planner --out "$folder/$arm" --record 1 --stop --sense models/turn_sense.npz "${args[@]}"
    .venv/bin/python scripts/hand_audit.py "$folder/$arm"
done
