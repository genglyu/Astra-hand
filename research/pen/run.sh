#!/usr/bin/env bash
# Independent desktop manipulation experiments. Paths resolve from this checkout.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl LP_NUM_THREADS=1
export OUT="${OUT:-outputs/v5}" JOBS="${JOBS:-1}"
case "${PEN_GL:-mesa}" in
    mesa)   vendor=50_mesa;   export LIBGL_ALWAYS_SOFTWARE=1 ;;
    nvidia) vendor=10_nvidia; export LIBGL_ALWAYS_SOFTWARE=0 ;;
    *) echo 'PEN_GL must be mesa or nvidia.' >&2; exit 2 ;;
esac
export __EGL_VENDOR_LIBRARY_FILENAMES="/usr/share/glvnd/egl_vendor.d/$vendor.json"
py=.venv/bin/python
case "${1:-help}" in
    setup)
        bash scripts/setup.sh
        bash scripts/setup_t800.sh
        ;;
    edge)
        "$py" deploy/hand_edge/hand_runtime.py --repeat 3
        ;;
    test)
        "$py" scripts/hand_test.py --world --capture deploy/hand_edge/sensors_0.npz
        "$py" scripts/desk_test.py
        "$py" scripts/desk_late_test.py
        "$py" scripts/desk_hold_test.py
        "$py" research/pen/relief_test.py
        ;;
    validate)
        python3 research/pen/validate.py "${2:-reports/pen}"
        ;;
    pair)
        shift
        "$py" scripts/desk_pair.py --root "$OUT" "$@"
        ;;
    smoke)
        mkdir -p "$OUT"
        trial=$(mktemp -d "$OUT/smoke.XXXXXXXX")
        echo "Smoke test files will be kept in $trial"
        "$py" scripts/desk_trial.py --jobs 1 --groups opposite=1,roll=1 --seed 26122873 \
            --samples --record 1 --sense models/turn_sense.npz --out "$trial/desk"
        "$py" scripts/hand_audit.py "$trial/desk"
        "$py" scripts/turn_check.py --src "$trial/desk" --out "$trial/forecast"
        "$py" scripts/hand_export.py --src "$trial/desk" --folder "$trial/hand_edge"
        ;;
    resume)
        shift
        "$py" scripts/desk_resume.py --root "$OUT" "$@"
        ;;
    desk|forget|slow|pulse|stop|score|forecast)
        bash scripts/hand_evaluate.sh "$1"
        ;;
    export)
        "$py" scripts/hand_export.py --src "$OUT/desk" --folder "$OUT/hand_edge"
        ;;
    response)
        arm="${2:-all}"
        research/pen/response.sh "$arm"
        if [[ "$arm" == all ]]; then
            "$py" scripts/hand_audit.py "$OUT"/response/{adaptive,calibrate,lead,relieve}
        else
            "$py" scripts/hand_audit.py "$OUT/response/$arm"
        fi
        ;;
    fit)
        "$py" scripts/pass_load_fit.py --out "$OUT/probe/training.json"
        ;;
    probe)
        exec research/pen/probe.sh "${2:-all}"
        ;;
    load-check)
        "$py" scripts/pass_load_check.py --root "$OUT" --out "$OUT/probe/load_probe.json"
        "$py" scripts/pass_load_check.py --root "$OUT" --at-release --out "$OUT/probe/load_release.json"
        ;;
    pixels)
        "$py" scripts/desk_pixels.py --root "$OUT" --out "$OUT/pixels/${PEN_GL:-mesa}.json"
        ;;
    pixels-turn)
        "$py" scripts/desk_pixels.py --root "$OUT" --runs grips/nominal grips/random \
            corner_spin/base corner_spin/guard probe/default probe/fused \
            --out "$OUT/pixels/turn/${PEN_GL:-mesa}.json"
        ;;
    pixels-turn-check)
        python3 research/pen/pixels.py --root "$OUT" --turn
        ;;
    pixels-check)
        python3 research/pen/pixels.py --root "$OUT"
        ;;
    grips)
        exec research/pen/grips.sh "${2:-all}"
        ;;
    hold)
        shift
        exec "$py" scripts/desk_hold.py --root "$OUT" "$@"
        ;;
    late)
        shift
        exec "$py" scripts/desk_late.py --root "$OUT" "$@"
        ;;
    relief-clock)
        shift
        "$py" research/pen/relief_clock.py "$OUT/response/relieve_device" "$@"
        ;;
    relief-edge)
        batch="${2:-response}"
        "$py" scripts/desk_relief_export.py --root "$OUT" "$batch"
        "$py" research/pen/relief_replay.py "$OUT/$batch/relieve_device"
        ;;
    relief)
        exec research/pen/relief.sh "${2:-all}"
        ;;
    sweep)
        exec research/pen/sweep.sh "${2:-all}"
        ;;
    corner-spin)
        exec research/pen/corner_spin.sh "${2:-all}"
        ;;
    corners)
        research/pen/corners.sh
        ;;
    guidance)
        for mode in predict last long loose fixed; do
            "$py" scripts/pick_check.py --jobs "$JOBS" --groups roll=96,jolt=96 --slide \
                --seed 80731137 --record 1 --guidance "$mode" --out "$OUT/guidance/$mode"
            "$py" scripts/hand_audit.py "$OUT/guidance/$mode"
        done
        "$py" scripts/hand_stats.py --guidance "$OUT/guidance"
        ;;
    pickup)
        "$py" scripts/pick_check.py --jobs "$JOBS" --slide --record 1 --seed 29678922 \
            --groups opposite=64,mixed=64,hardware=48,drop=32,recovery=32,boundary=32,shifted=16,area=64,rim=48 \
            --out "$OUT/pickup"
        "$py" scripts/hand_audit.py "$OUT/pickup"
        ;;
    coverage)
        if [[ -e "$OUT/coverage/results.jsonl" ]]; then
            echo "Choose a new OUT folder for coverage." >&2
            exit 1
        fi
        "$py" scripts/pick_map.py --count 960 --seed 38150699 --jobs "$JOBS" --out "$OUT/coverage"
        "$py" scripts/pick_envelope.py "$OUT/coverage"
        "$py" scripts/pick_check.py --for-transfer --cases "$OUT/coverage/extensions.json" \
            --jobs "$JOBS" --seed 38150699 --slide --record-rows 4 --out "$OUT/extensions"
        "$py" scripts/hand_audit.py "$OUT/extensions"
        ;;
    reflex)
        if [[ -e "$OUT/reflex/metrics.json" ]]; then
            echo "Choose a new OUT folder for reflex." >&2
            exit 1
        fi
        "$py" scripts/pinch_test.py --jobs "$JOBS" --calibration models/training/pinch_reference.npz --folder "$OUT/reflex"
        ;;
    film)
        for group in mixed drop; do
            "$py" scripts/desk_film.py --group "$group" --desk "$OUT/desk" --out "$OUT"
        done
        .venv/bin/python research/pen/media.py --root "$OUT"
        ;;
    grip-film)
        "$py" scripts/desk_film.py --desk "$OUT/grips/random" --group random --out "$OUT"
        "$py" research/pen/media.py --root "$OUT" --groups random
        ;;
    media)
        groups=(mixed drop)
        if [[ -f "$OUT/desk_random.json" ]]; then groups+=(random); fi
        "$py" research/pen/media.py --root "$OUT" --groups "${groups[@]}"
        ;;
    evidence|core|survey)
        scope=()
        if [[ "$1" != evidence ]]; then scope=("--$1"); fi
        "$py" scripts/desk_evidence.py --root "$OUT" --out "$OUT/evidence" "${scope[@]}"
        if [[ "$1" != core ]]; then
            python3 research/pen/paired_load.py "$OUT/evidence"
            python3 research/pen/opposite_funnel.py --root "$OUT"
        fi
        if [[ "$1" == evidence ]]; then python3 research/pen/relief_diagnostic.py --root "$OUT"; fi
        "$py" scripts/desk_wrist.py --root "$OUT"
        python3 research/pen/validate.py "$OUT/evidence"
        ;;
    relief-first)
        python3 research/pen/relief_diagnostic.py --root "$OUT"
        ;;
    funnel)
        python3 research/pen/opposite_funnel.py --root "$OUT"
        ;;
    paired-load)
        python3 research/pen/paired_load.py "${2:-$OUT/evidence}"
        ;;
    wrist)
        "$py" scripts/desk_wrist.py --root "$OUT"
        python3 research/pen/validate.py "$OUT/evidence"
        ;;
    site)
        python3 research/pen/site.py --root "$OUT"
        ;;
    full)
        for study in desk forget slow pulse stop score forecast export pickup coverage guidance reflex response corners grips probe corner-spin sweep relief load-check film grip-film evidence site; do
            research/pen/run.sh "$study"
        done
        ;;
    help|-h|--help)
        cat <<'USAGE'
research/pen/run.sh COMMAND                 [OUT=outputs/v5, PEN_GL=mesa|nvidia, JOBS=1]
  validate [FOLDER]   check the published paired CSVs using standard Python
  setup               provision the frozen models and simulation dependencies
  edge | test | smoke replay the NumPy kit, run tests or simulate four desk trials
  hold prepare|collect|audit|report [diagnostic|independent] [ontime|late|hold]
  late prepare|collect|audit|report [original|even|odd] [ontime|late|preview]
  relief-first        compare first-turn sensor permission on matched valid starts
  relief-clock [--out FOLDER]    pace the response replay at 1 kHz on two Linux CPU cores
  relief-edge [response|relief]    check the optional relief correction from saved RGB and angles
  pair --x-mm X --y-mm Y --yaw-deg A   one custom matched pair (see pair --help)
  desk | forget | slow | pulse | stop | score | forecast | export
  resume KIND [--preview]   recover a stopped desk, response/ARM or corners/ARM study
  pickup | coverage | guidance | reflex | response [ARM] | corners | corner-spin [ARM] | sweep [ARM] | relief [ARM] | grips [ARM] | fit | probe [ARM]
  film | grip-film | media | paired-load | funnel | wrist | pixels | pixels-check | pixels-turn | pixels-turn-check | load-check | core | survey | evidence | site
  full                run all studies in a fresh OUT directory
USAGE
        ;;
    *) echo "Unknown command. Run research/pen/run.sh help" >&2; exit 2 ;;
esac
