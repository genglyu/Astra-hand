#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl
export LP_NUM_THREADS="${LP_NUM_THREADS:-1}"
export __EGL_VENDOR_LIBRARY_FILENAMES="${__EGL_VENDOR_LIBRARY_FILENAMES:-/usr/share/glvnd/egl_vendor.d/50_mesa.json}"
folder=${OUT:-outputs/v5}/relief
case "${1:-all}" in
    adaptive|relieve) arms=("$1") ;;
    all) arms=(adaptive relieve) ;;
    *) echo "usage: research/pen/relief.sh [all|adaptive|relieve]" >&2; exit 2 ;;
esac
.venv/bin/python scripts/desk_relief.py --out "$folder/cases.json"
for arm in "${arms[@]}"; do
    .venv/bin/python scripts/desk_trial.py --jobs 1 --cases "$folder/cases.json" \
        --seed 39103561 --isolated-planner --policy "$arm" --stop \
        --record 1 --landing-audit --onset-audit --sense models/turn_sense.npz --out "$folder/$arm"
    .venv/bin/python scripts/hand_audit.py "$folder/$arm"
done
