#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cmd=${1:-demo}
if (( $# )); then shift; fi
run_simulation_script() {
    export MUJOCO_GL="${MUJOCO_GL:-egl}"
    local mesa=/usr/share/glvnd/egl_vendor.d/50_mesa.json
    if [[ "$MUJOCO_GL" == egl && -r "$mesa" && -z "${__EGL_VENDOR_LIBRARY_FILENAMES:-}" ]]; then
        export __EGL_VENDOR_LIBRARY_FILENAMES="$mesa" LP_NUM_THREADS="${LP_NUM_THREADS:-1}"
        export LIBGL_ALWAYS_SOFTWARE=1
    fi
    exec .venv/bin/python "scripts/${cmd//-/_}.py" "$@"
}
case "$cmd" in
    setup) exec scripts/setup.sh "$@" ;;
    setup-t800) exec scripts/setup_t800.sh "$@" ;;
    hand-evaluate) exec bash scripts/hand_evaluate.sh "$@" ;;
    hand-runtime) run_simulation_script --folder deploy/hand_edge "$@" ;;
    hand-test|hand-audit|hand-stats|hand-export|turn-check) run_simulation_script "$@" ;;
    glove-evaluate) exec scripts/glove_evaluate.sh "$@" ;;
    glove-test|glove-modes|glove-compact|glove-cycles|glove-coupling|glove-support|glove-isolation|glove-contact|glove-precision|glove-bus|glove-audit|glove-film|glove-export) run_simulation_script "$@" ;;
    card-sheet) exec /usr/bin/python3 scripts/card_sheet.py "$@" ;;
    chop-trial|chopsticks) exec .venv/bin/python scripts/chop_record.py "$@" ;;
    chop-demo)
        if [[ " $* " == *" --view "* || " $* " == *" --view="* ]]; then
            exec env -u WAYLAND_DISPLAY XDG_SESSION_TYPE=x11 MUJOCO_GL=glfw .venv/bin/python scripts/chop_demo.py "$@"
        fi
        exec .venv/bin/python scripts/chop_demo.py "$@" ;;
    # Archive cameras were exposed with the Mesa rasterizer. Keep offscreen
    # rendering independent of GPU use by Cycles when Mesa is installed.
    palm-drop|palm-trials) run_simulation_script "$@" ;;
    handoff|dual-drive|dual-retry|return-study|dual-movie|roundtrip|roundtrip-trials|pass-compare|wrist-clearance|pass-trials|dual-pass|dual-trials|dual-drop|transfer-pose|transfer-trials|wrist-transfer|wrist-repeat|wrist-timing|wrist-export|wrist-review|wrist-mount|wrist-align|wrist-drop|wrist-fixed|wrist-movie|wrist-peek|wrist-preflight|wrist-rise|wrist-stress|wrist-validate) run_simulation_script "$@" ;;
    magic-check|magic-cups|magic-drop|magic-feedback|magic-movie|magic-pinch|magic-render|magic-rise|magic-trials) run_simulation_script "$@" ;;
    card-apply|card-bench|card-gauge|card-tracking|card-validation|card-wrench) run_simulation_script "$@" ;;
    pinch-audit|pinch-movie|pinch-trials|pinch-vision) run_simulation_script "$@" ;;
    nail-coin|nail-movie|nail-scan|nail-trials) run_simulation_script "$@" ;;
    rim-coin|rim-trials) run_simulation_script "$@" ;;
    chop-bench|chop-chain|chop-check|chop-compare|chop-cues|chop-design|chop-diagram|chop-forward|chop-forward-movie|chop-human|chop-loads|chop-mat|chop-mat-movie|chop-mat-pause|chop-mat-test|chop-mat-trials|chop-movie|chop-pickup|chop-pickup-movie|chop-pickup-trials|chop-pose|chop-record|chop-registered|chop-release|chop-release-movie|chop-render|chop-repeat|chop-roundtrip|chop-scan|chop-scan-movie|chop-scan-trials|chop-slip|chop-slip-movie|chop-sort|chop-sort-movie|chop-sort-trials|chop-story|chop-tail|chop-turn|chop-turn-movie|chop-wrist|chop-wrist-movie|chop-wrist-test|chop-yaw) run_simulation_script "$@" ;;
    catch-audit|low-trials|catch-movie|catch-trials|blind-movie|case-movie|cup-movie|cup-trials|drop-movie|drop-trials|peek-trials|scan-movie|t800-loop) run_simulation_script "$@" ;;
    t800-urdf|paired-tasks|t800-dual|t800-model|t800-trial|t800-record|t800-render|t800-movie|t800-sight|t800-audit) exec .venv/bin/python "scripts/${cmd//-/_}.py" "$@" ;;
    t800-view) exec env -u WAYLAND_DISPLAY XDG_SESSION_TYPE=x11 MUJOCO_GL=glfw .venv/bin/python scripts/t800_view.py "$@" ;;
    demo) exec .venv/bin/python scripts/demo.py "$@" ;;
    inhand) exec .venv/bin/python scripts/inhand.py "$@" ;;
    inhand-movie) exec .venv/bin/python scripts/inhand_movie.py "$@" ;;
    apple-pair) exec .venv/bin/python scripts/apple_pair.py "$@" ;;
    finger-compare) exec .venv/bin/python scripts/finger_compare.py "$@" ;;
    five-movie) exec .venv/bin/python scripts/five_movie.py "$@" ;;
    weighted) exec .venv/bin/python scripts/weighted.py "$@" ;;
    prop) exec .venv/bin/python scripts/prop_trial.py "$@" ;;
    roles) exec .venv/bin/python scripts/roles.py "$@" ;;
    weight-train) exec .venv/bin/python scripts/weight_train.py "$@" ;;
    bench) exec .venv/bin/python scripts/bench_v3.py "$@" ;;
    rgb-bench) exec .venv/bin/python scripts/rgb_camera.py "$@" ;;
    shutter) exec .venv/bin/python scripts/shutter.py ;;
    refine) exec .venv/bin/python scripts/refine.py "$@" ;;
    effort-train) exec .venv/bin/python scripts/effort_train.py "$@" ;;
    effort-eval|effort-feedback|effort-movie|sight-data|sight-eval|sight-bank|sight-policy|sight-loop|sight-align|sight-port|sight-movie|sight-demo|sight-layout|sight-clock|check-learning)
        exec .venv/bin/python "scripts/${cmd//-/_}.py" "$@" ;;
    pen-train) exec bash scripts/pen_train.sh "$@" ;;
    pen-evaluate) exec bash scripts/pen_evaluate.sh "$@" ;;
    pen-characterize|pen-complete|toss-cradle|toss-decide-train|toss-rotate|toss-read|toss-chain|pen-bank|pen-steady|pen-resume|pen-delay-train|toss-robust|toss-secure|toss-align|toss-forecast|pen-pretrain|pen-catch|pen-rl|pen-turn|pen-memory|pen-grip|pen-release|pen-hop|pen-follow|toss-train|toss-identify)
        export PYTHONPATH="$PWD/.cache/adapt/cpu${PYTHONPATH:+:$PYTHONPATH}"
        mkdir -p .cache/adapt
        run_simulation_script "$@" ;;
    pen-runtime) run_simulation_script --folder deploy/pen_edge "$@" ;;
    vision-runtime) run_simulation_script --folder deploy/pen_vision "$@" ;;
    pen-stats|pen-assay|pen-unknown|pen-audit|pen-crosscheck|pen-mixed|pen-continuous-film|pen-endurance-film|pen-shift|pen-latency|pen-streak|pen-retry|pen-pairs|pen-inertia|pen-export|toss-field|toss-select|toss-channels|toss-occlusion-film|toss-landing-film|toss-shift|toss-long|toss-recheck|toss-series|toss-repeat|pen-short|pen-bench|pen-verify|pen-flight|pen-film|pen-wrench|toss-eval|toss-fast|toss-information|toss-film|spring-hand|spring-bench|spring-load|spring-spin|spring-split|spring-film)
        run_simulation_script "$@" ;;
    pen-template) exec python3 scripts/pen_template.py "$@" ;;
    spin-run|spin-audit|spin-recording|spin-endurance|spin-bench|spin-effort|spin-occlusion|spin-roll-eval|spin-shear|spin-memory|spin-memory-movie|spin-port|spin-plate|spin-render|spin-movie|snap-play|snap-render|snap-movie|poker-play|poker-bench|poker-trade|poker-render|poker-movie|poker-sight|poker-scale|trick-eval|stage-bench|stage-render|stage-movie|stage-show|walk-bench|check-stage)
        exec .venv/bin/python "scripts/${cmd//-/_}.py" "$@" ;;
    view) exec env -u WAYLAND_DISPLAY XDG_SESSION_TYPE=x11 .venv/bin/python scripts/view.py "$@" ;;
    isaac) exec scripts/isaac.sh "$@" ;;
    sweep) exec .venv/bin/python scripts/sweep.py ;;
    sensors)
        .venv/bin/python scripts/sensors.py
        exec .venv/bin/python scripts/cameras.py ;;
    optimize) exec .venv/bin/python scripts/optimize.py "$@" ;;
    train) exec .venv/bin/python scripts/learn.py "$@" ;;
    edge) exec .venv/bin/python scripts/experiment.py "$@" ;;
    noise) exec .venv/bin/python scripts/noise.py "$@" ;;
    report) exec .venv/bin/python scripts/report.py "$@" ;;
    port) exec .venv/bin/python scripts/port.py "$@" ;;
    export) exec .venv/bin/python scripts/export.py ;;
    compare-movie) exec .venv/bin/python scripts/compare_movie.py "$@" ;;
    movie) exec scripts/movie.sh ;;
    package) exec .venv/bin/python scripts/package.py "$@" ;;
    check) exec .venv/bin/python scripts/check.py ;;
    *)
        status=0
        if [[ "$cmd" != help && "$cmd" != -h && "$cmd" != --help ]]; then
            status=2
            exec 1>&2
        fi
        echo "Usage: ./run.sh <command> [options]"
        sed -n -E 's/^    ([a-z][a-z0-9|-]*)\).*/  \1/p' "$0" | tr '|' ' '
        exit "$status" ;;
esac
