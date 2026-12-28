#!/usr/bin/env bash
# Frozen comparison. All arms get the same paired inputs and sensor stop rule.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl
export LP_NUM_THREADS="${LP_NUM_THREADS:-1}"
export __EGL_VENDOR_LIBRARY_FILENAMES="${__EGL_VENDOR_LIBRARY_FILENAMES:-/usr/share/glvnd/egl_vendor.d/50_mesa.json}"
folder=${OUT:-outputs/v5}/response
main=hardware=96,recovery=24,mixed=8,opposite=8,roll=8
subset=hardware=32,recovery=8,mixed=2,opposite=2,roll=2
run_arm() {
    .venv/bin/python scripts/desk_trial.py --jobs 1 --seed 39102683 --record 1 \
        --groups "$2" --policy "$1" --out "$folder/$1" --sense models/turn_sense.npz --stop
}
case "${1:-all}" in
    adaptive|calibrate) run_arm "$1" "$main" ;;
    lead|relieve) run_arm "$1" "$subset" ;;
    all)
        for mode in adaptive calibrate; do run_arm "$mode" "$main"; done
        for mode in lead relieve; do run_arm "$mode" "$subset"; done
        ;;
    *) echo "usage: research/pen/response.sh [all|adaptive|calibrate|lead|relieve]" >&2; exit 2 ;;
esac
