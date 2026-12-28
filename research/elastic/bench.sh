#!/usr/bin/env bash
# Rebuild independently of earlier, version-frozen campaigns.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
py=.venv/bin/python
jobs=${JOBS:-2}
base=${BENCH_DIR:-outputs/glove/size_check}

case "${1:-check}" in
    check)
        "$py" -B scripts/glove_bench_test.py -v
        ;;
    prepare)
        "$py" -B scripts/glove_prepare.py --jobs "$jobs"
        ;;
    evaluate)
        "$py" -B scripts/glove_prepare.py --jobs "$jobs"
        "$py" -B scripts/glove_hold191.py --jobs "$jobs" --out "$base/hold"
        "$py" -B scripts/glove_bias191.py --jobs "$jobs" --out "$base/bias"
        "$py" -B scripts/glove_open191.py --jobs "$jobs" --file "$base/empty.json"
        "$py" -B scripts/glove_reference.py --jobs "$jobs" --out "$base/reference"
        ;;
    replay)
        for name in hold bias reference; do
            "$py" -B scripts/glove_replay191.py --jobs "$jobs" --folder "$base/$name"
        done
        "$py" -B scripts/glove_ledger.py --src "$base"
        ;;
    movie)
        export MUJOCO_GL=${MUJOCO_GL:-egl}
        mesa=/usr/share/glvnd/egl_vendor.d/50_mesa.json
        if [[ $MUJOCO_GL == egl && -r "$mesa" && -z "${__EGL_VENDOR_LIBRARY_FILENAMES:-}" ]]; then
            export __EGL_VENDOR_LIBRARY_FILENAMES="$mesa" LP_NUM_THREADS=1 LIBGL_ALWAYS_SOFTWARE=1
        fi
        "$py" -B scripts/glove_panel.py --folder "$base/reference"
        "$py" -B scripts/glove_bench_film.py --folder "$base/reference"
        ;;
    *)
        echo 'Run bash research/elastic/bench.sh check|prepare|evaluate|replay|movie' >&2
        exit 2
        ;;
esac
