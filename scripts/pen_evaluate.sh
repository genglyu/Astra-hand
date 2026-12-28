#!/usr/bin/env bash
# Run one stage in a fresh copy, or verify existing v4 sensor recordings.
set -euo pipefail
cd "$(dirname "$0")/.."
phase=${1:-help}
work=outputs/v4/pen
run() {
    printf '\n+ ./run.sh'
    printf ' %q' "$@"
    printf '\n'
    ./run.sh "$@"
}
case "$phase" in
    help|--help|-h)
        printf '%s\n' 'Usage: ./run.sh pen-evaluate {spin|repeat|sense|toss|field|spring|verify|movies|all}' \
          'For a fresh run install the simulators, assets and pen-train deps, then use the supplied weights.' \
          'Use a fresh output directory for changed weights. Evaluation scripts may reuse records protected by hashes.' \
          'The runtime-only checks are ./run.sh pen-runtime and ./run.sh vision-runtime.'
        exit 0 ;;
    spin|repeat|sense|toss|field|spring|verify|movies|all) ;;
    *) echo "Unknown phase $phase" >&2; exit 2 ;;
esac
mkdir -p "$work" .cache/adapt
# Pick the same renderer used for v4. Respect an explicit EGL configuration.
vendor=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
if [[ -z "${__EGL_VENDOR_LIBRARY_FILENAMES:-}" && -r "$vendor" && -e /dev/nvidia0 ]]; then
    export __EGL_VENDOR_LIBRARY_FILENAMES="$vendor" LIBGL_ALWAYS_SOFTWARE=0
fi
if [[ "$phase" == spin || "$phase" == all ]]; then
    run pen-bench all
    run pen-bench adaptive --group in_grip --model models/pen_open.npz --folder "$work/transfer"
    for mode in adaptive reset swap; do
        run pen-bench "$mode" --group in_grip --model models/pen_hop.npz --folder "$work/mini"
    done
    run pen-short
    run pen-shift
    run pen-latency
    run pen-latency --seed 592711 --pairs 32 --folder "$work/timing2"
    run pen-pairs
    run pen-mixed
fi
if [[ "$phase" == repeat || "$phase" == all ]]; then
    run pen-retry
    run pen-streak
    run pen-streak --steady models/pen_steady.npz --folder "$work/steady"
    run pen-assay
    run pen-unknown
fi
if [[ "$phase" == sense || "$phase" == all ]]; then
    run pen-flight
    run pen-wrench
    run toss-information
    run toss-information --home
    run toss-information --probe
fi
if [[ "$phase" == toss || "$phase" == all ]]; then
    run toss-eval
    for model in high home probe rotate; do run toss-eval "--$model"; done
    run toss-fast
    run toss-series
    run toss-series --folder "$work/anchor" --model models/pen_toss_anchor.npz
    run toss-series --folder "$work/probe_series" --model models/pen_toss_probe.npz --mode adaptive --mode delay6
    run toss-long
    run toss-shift
    run toss-shift --model models/pen_toss_robust.npz --folder "$work/robust_shift"
    run pen-inertia
    run toss-forecast --evaluate
    run toss-recheck
    run toss-recheck --model models/pen_toss_chain.npz --folder "$work/chain"
    for model in turnback sweep tail arc; do
        run toss-recheck --model "models/pen_toss_$model.npz" --folder "$work/$model" \
            --mode nominal_feedback --mode tilt_feedback --mode combined_feedback
    done
fi
if [[ "$phase" == field || "$phase" == all ]]; then
    run toss-field
    run toss-read --evaluate
    run toss-channels
    run toss-channels --mode feedback --mode partial --cycles 20 --folder "$work/toss_endurance"
    for model in sweep tail arc; do
        run toss-field --model "models/pen_toss_$model.npz" --folder "$work/field_$model" \
            --mode feedback --mode partial --mode missing
    done
    run toss-read --model models/pen_toss_sweep.npz --out models/pen_toss_sweep_read.npz \
        --test "$work/field_sweep" --evaluate
    run toss-channels --model models/pen_toss_sweep.npz --mode before --mode late --mode early \
        --mode joints --folder "$work/channels_sweep"
    run toss-select
fi
if [[ "$phase" == spring || "$phase" == all ]]; then
    run spring-hand --t800
    run spring-bench
    run spring-load
    run spring-spin
    run spring-split
fi
if [[ "$phase" == verify || "$phase" == all ]]; then
    run pen-verify --deploy deploy/pen_edge
    run pen-verify --folder "$work/transfer" --model models/pen_open.npz
    run pen-verify --folder "$work/mini" --model models/pen_hop.npz
    run pen-short --verify
    run pen-assay --check
    run pen-audit
    run pen-crosscheck
    run pen-stats
    run pen-export
fi
if [[ "$phase" == movies || "$phase" == all ]]; then
    run pen-film
    run pen-film --group in_grip
    run pen-film --hop
    run pen-continuous-film
    run pen-endurance-film
    run toss-film
    run toss-repeat
    run toss-landing-film
    run toss-occlusion-film
    run spring-film
fi
