#!/usr/bin/env bash
# Use a throwaway, read-only snapshot of the pinned control source and models.
set -euo pipefail
cd "$(dirname "$0")/../.."
root="$PWD"
pin=00dd64a58ef2c3bd79d02659527126bac2b16c7d
out="$root/.cache/vision/transfer"
mkdir -p "$out"
py="$root/.venv/bin/python"
jobs=${JOBS:-2}
case "$jobs" in
    1|2|3|4|5|6) ;;
    *) echo "JOBS must be 1 to 6" >&2; exit 2 ;;
esac
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
export PYTHONPATH="$root/.cache/adapt/cpu"
git cat-file -e "$pin^{commit}"
tmp=$(mktemp -d "$out/snapshot.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
git archive "$pin" scripts models | tar -x -C "$tmp"
ln -s "$root/assets" "$tmp/assets"
cd "$tmp"
case "${1:-planned}" in
    planned)
        folder="$out/sweep/planned"
        "$py" -B scripts/desk_sweep.py --out "$out/sweep/cases.json"
        echo "2054b166cf8d7a053d9033ed0f8ee1aa25aa0c8f6afcab8ee5589fddb2a6e895  $out/sweep/cases.json" | sha256sum -c -
        args=(--cases "$out/sweep/cases.json" --seed 39103381 --grip-seed 39103383 --edge-guard --landing-audit) ;;
    nominal|random)
        folder="$out/grips/$1"
        args=(--groups opposite=24,mixed=24 --seed 39102853 --stop)
        if [[ "$1" == random ]]; then args+=(--grip-seed 39102854); fi ;;
    *) echo "usage: research/vision/replay_desk.sh planned|nominal|random" >&2; exit 2 ;;
esac
if [[ "${2:-}" == resume ]]; then
    PYTHONPATH="$tmp/scripts:$PYTHONPATH" "$py" -B "$root/research/vision/desk_resume_pool.py" "$folder" --jobs "$jobs"
else
    "$py" -B scripts/desk_trial.py --jobs "$jobs" --isolated-planner --sense models/turn_sense.npz \
        --samples --record 1 --out "$folder" "${args[@]}"
fi
"$py" -B scripts/hand_audit.py "$folder"
