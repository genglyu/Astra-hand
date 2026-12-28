#!/usr/bin/env bash
# Independent fixed-wrist research. Does not update shared policy weights.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
export PYTHONPATH=scripts:.cache/adapt/cpu
jobs=${JOBS:-2}
case "$jobs" in
  1|2|3|4) ;;
  *) echo "JOBS must be 1 to 4" >&2; exit 2 ;;
esac
py=${PYTHON_BIN:-.venv/bin/python}
vision_step() {
    local script=$1
    shift
    "$py" -B "research/vision/$script.py" "$@"
}
vision_stage() {
    case "$1" in
        smoke) vision_step smoke ;;
        check) vision_step smoke; vision_step verify ;;
        desk-test)
            vision_step desk_test
            vision_step recovery_test ;;
        handover)
            for scope in grips corners sweep mesa_sweep mesa_grips; do
                vision_step desk_events "$scope"
                vision_step desk_analysis "$scope"
            done
            vision_step desk_backends sweep
            vision_step desk_backends grips ;;
        fixed-pose) vision_step desk_fixed ;;
        desk-charts) vision_step desk_charts ;;
        desk-incident) vision_step desk_incident ;;
        desk-once) vision_step desk_once ;;
        desk-manifest) vision_step desk_manifest ;;
        desk-check)
            vision_stage desk-test
            vision_step desk_verify ;;
        recovery)
            vision_step recovery_analysis logic
            vision_step recovery_analysis holdout ;;
        bank)
            mkdir -p .cache/vision
            "$py" -B scripts/turn_bank.py --jobs "$jobs" --size 64 --batches 32 \
                --repeat 3 --seed 14291228 --out .cache/vision/wrist.npz ;;
        train) vision_step train ;;
        calibrate)
            vision_step rgb_development --jobs "$jobs"
            vision_step calibrate_rgb
            vision_step fit_confidence
            vision_step fit_properties ;;
        closed)
            vision_step closed_loop --jobs "$jobs"
            vision_step evaluate closed ;;
        desk)
            vision_step evaluate desk
            vision_step rgb_audit
            vision_step timing ;;
        bands)
            vision_step bands_development --jobs "$jobs"
            vision_step check_partial bands ;;
        pilot|partial)
            vision_step partial_loop "$1" --jobs "$jobs"
            vision_step check_partial "$1" ;;
        shifted)
            vision_step shifted --jobs "$jobs"
            vision_step check_properties shifted ;;
        properties) vision_step property_replay ;;
        long_gap)
            vision_step long_gap --jobs "$jobs"
            vision_step check_long_gap ;;
        deadlines) vision_step check_long_gap --diagnostics ;;
        continuous) vision_step check_properties continuous ;;
        guard) vision_step check_partial guard ;;
        partitions) vision_step partition ;;
        figures) vision_step figures ;;
        trace) vision_step trace_chart ;;
        timing) vision_step timing ;;
        v4) vision_step check_v4 ;;
        all)
            for phase in bank train calibrate closed desk bands pilot partial shifted properties long_gap deadlines continuous guard partitions figures trace check; do
                vision_stage "$phase"
            done ;;
        -h|--help|help)
            echo "research/vision/run.sh smoke|check|closed|desk|partial|shifted|properties|long_gap|deadlines|continuous|guard|partitions|figures|trace|timing|v4"
            echo "Desk transfer replay: desk-test|handover|fixed-pose|recovery|desk-charts|desk-incident|desk-once|desk-manifest|desk-check"
            echo "Development and full rerun: bank|train|calibrate|bands|pilot|all" ;;
        *) echo "Unknown stage $1" >&2; exit 2 ;;
    esac
}
vision_stage "${1:-smoke}"
