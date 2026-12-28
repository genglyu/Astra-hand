#!/usr/bin/env bash
# Collect a sealed, all-new scene list using the original actor and stop rule.
# Supplemental readout code does not run in this process.
set -euo pipefail
cd "$(dirname "$0")/../.."
root="$PWD"
pin=00dd64a58ef2c3bd79d02659527126bac2b16c7d
parent="$root/.cache/vision/transfer"
out="$parent/recovery/frozen"
jobs=${JOBS:-2}
case "$jobs" in
    1|2|3|4|5|6) ;;
    *) echo "JOBS must be 1 to 6" >&2; exit 2 ;;
esac
py="$root/.venv/bin/python"
mkdir -p "$parent/recovery"
if [[ -e "$out" ]]; then
    echo "Preserving existing holdout directory $out" >&2
    exit 2
fi
export MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 CUDA_VISIBLE_DEVICES=""
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 LP_NUM_THREADS=1
export PYTHONPATH="$root/.cache/adapt/cpu"
tmp=$(mktemp -d "$parent/recovery_source.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
git archive "$pin" scripts models | tar -x -C "$tmp"
ln -s "$root/assets" "$tmp/assets"
cd "$tmp"
"$py" -B scripts/desk_trial.py --jobs "$jobs" --groups opposite=24,mixed=24 \
    --seed 69129517 --grip-seed 69129518 --isolated-planner --stop \
    --samples --record 1 --sense models/turn_sense.npz --out "$out"
"$py" -B scripts/hand_audit.py "$out"
