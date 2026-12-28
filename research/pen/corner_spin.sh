#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl
export LP_NUM_THREADS="${LP_NUM_THREADS:-1}"
export __EGL_VENDOR_LIBRARY_FILENAMES="${__EGL_VENDOR_LIBRARY_FILENAMES:-/usr/share/glvnd/egl_vendor.d/50_mesa.json}"
folder=${OUT:-outputs/v5}/corner_spin
case "${1:-all}" in
    base|guard) arms=("$1") ;;
    all) arms=(base guard) ;;
    *) echo "usage: research/pen/corner_spin.sh [all|base|guard]" >&2; exit 2 ;;
esac
.venv/bin/python scripts/pick_corner.py --full-task --out "$folder/cases.json"
for arm in "${arms[@]}"; do
    args=()
    if [[ "$arm" == guard ]]; then args+=(--edge-guard); fi
    .venv/bin/python scripts/desk_trial.py --jobs 1 --cases "$folder/cases.json" \
        --seed 39103019 --isolated-planner --grip-seed 39103020 \
        --record 1 --stop --sense models/turn_sense.npz --out "$folder/$arm" "${args[@]}"
    .venv/bin/python scripts/hand_audit.py "$folder/$arm"
done
