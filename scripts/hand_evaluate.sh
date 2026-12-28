#!/usr/bin/env bash
# Explicit, reproducible runs on previously unseen paired desk layouts.
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl
if [[ -z "${__EGL_VENDOR_LIBRARY_FILENAMES:-}" ]]; then
    export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
fi
export LIBGL_ALWAYS_SOFTWARE="${LIBGL_ALWAYS_SOFTWARE:-0}"
py=.venv/bin/python
folder=${OUT:-outputs/v5}
seed=26122873
main=opposite=64,mixed=64,hardware=48,boundary=24,roll=24,drop=16,recovery=16,area=40,rim=24
subset=opposite=64,mixed=64,hardware=32,roll=16
function run_desk_trial {
    local kind=$1 count=$2 group=$3
    shift 3
    "$py" scripts/desk_trial.py --jobs "${JOBS:-$count}" --seed "$seed" --groups "$group" \
        --out "$folder/$kind" --sense models/turn_sense.npz --record 1 "$@"
}
case "${1:-desk}" in
    desk) run_desk_trial desk 2 "$main" --samples ;;
    forget|slow) run_desk_trial "$1" 1 "$subset" --policy "$1" ;;
    pulse) run_desk_trial pulse 1 "$subset" --actor models/training/desk_regularized.npz ;;
    stop) run_desk_trial stop 1 "$subset" --stop ;;
    score)
        comparisons=()
        for tag in forget slow pulse stop; do
            if [[ -s "$folder/$tag/results.jsonl" ]]; then comparisons+=("$folder/$tag"); fi
        done
        "$py" scripts/hand_stats.py --desk "$folder/desk" --compare "${comparisons[@]}"
        "$py" scripts/hand_audit.py "$folder/desk" "${comparisons[@]}"
        ;;
    forecast) "$py" scripts/turn_check.py --src "$folder/desk" --out "$folder/forecast" ;;
    *) echo "usage: scripts/hand_evaluate.sh desk|forget|slow|pulse|stop|score|forecast" >&2; exit 2 ;;
esac
