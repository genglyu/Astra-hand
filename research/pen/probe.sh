#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl
export LP_NUM_THREADS="${LP_NUM_THREADS:-1}"
export __EGL_VENDOR_LIBRARY_FILENAMES="${__EGL_VENDOR_LIBRARY_FILENAMES:-/usr/share/glvnd/egl_vendor.d/50_mesa.json}"
folder=${OUT:-outputs/v5}/probe
case "${1:-all}" in
    default|fused) arms=("$1") ;;
    all) arms=(default fused) ;;
    *) echo "usage: research/pen/probe.sh [all|default|fused]" >&2; exit 2 ;;
esac
.venv/bin/python scripts/pass_load_fit.py --out "$folder/training.json"
for arm in "${arms[@]}"; do
    args=()
    if [[ "$arm" == fused ]]; then args+=(--probe-load models/training/probe_load.npz); fi
    .venv/bin/python scripts/desk_trial.py --jobs 1 --groups opposite=16,mixed=24,hardware=8 \
        --seed 39102913 --isolated-planner --grip-seed 39102914 --samples \
        --out "$folder/$arm" --record 1 --stop --sense models/turn_sense.npz "${args[@]}"
    .venv/bin/python scripts/hand_audit.py "$folder/$arm"
done
