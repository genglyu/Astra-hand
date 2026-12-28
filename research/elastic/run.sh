#!/usr/bin/env bash
# Explicit, opt-in experiments. Each named phase owns a different result path.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
workers=${JOBS:-3}

precision_trial() {
    local run=$1 law=$2 phase=$3 n=$4 seed=$5
    shift 5
    ./run.sh glove-isolation "$phase" --n "$n" --seed "$seed" --spiral "$law" \
        --damper 1 --jobs "$workers" --run "$run" "$@"
}
cycle_trial() {
    local run=$1 damper=$2 n=$3 seed=$4
    shift 4
    ./run.sh glove-cycles --system spiral --run "$run" --damper "$damper" --n "$n" \
        --seed "$seed" --feedback-ms 230 --blend-ms 150 --fade-ms 520 --jobs "$workers" "$@"
}
case "${1:-smoke}" in
    smoke)
        ./run.sh glove-test -v
        precision_trial smoke memory challenge 4 112706 --project
        ;;
    verify)
        for model in memory elastic linear; do
            precision_trial verify_"$model" "$model" challenge 512 936160224 --project
        done
        precision_trial verify_memory memory isolate 16 936160225 --project
        precision_trial verify_memory memory edge 96 936160226 --project
        precision_trial verify_memory memory dwell 1 936160227 --project
        ;;
    stability)
        ./run.sh glove-modes
        precision_trial capped_memory memory challenge 512 936160224 --cap
        ;;
    confirm)
        for model in memory elastic linear; do
            precision_trial repeat_"$model" "$model" challenge 512 57184307 --cap
        done
        precision_trial repeat_memory memory isolate 16 57184308 --cap
        precision_trial repeat_memory memory edge 96 57184309 --cap
        precision_trial repeat_memory memory dwell 1 57184310 --cap
        ;;
    balance)
        for method in cap balanced; do
            precision_trial probe_"$method" memory challenge 512 71680259 --"$method"
            precision_trial probe_"$method" memory edge 96 71680260 --"$method"
        done
        precision_trial probe_balanced memory isolate 16 71680261 --balanced
        precision_trial probe_balanced memory dwell 1 71680262 --balanced
        ;;
    integrated)
        cycle_trial integrated 1 64 10971544 --modes guard-recover --control balanced --reuse
        ./run.sh glove-support --run integrated --n 32 --seconds 30 --jobs "$workers" --control balanced
        ;;
    bench)
        .venv/bin/python -B scripts/glove_bench.py --jobs "$workers" --units 6 --n 32 --seed 20174401
        ;;
    check)
        .venv/bin/python -B research/elastic/check.py
        ;;
    report)
        .venv/bin/python -B scripts/glove_digest.py
        .venv/bin/python -B scripts/glove_charts.py
        .venv/bin/python -B scripts/glove_view.py
        .venv/bin/python -B research/elastic/check.py
        ;;
    film)
        export MUJOCO_GL=egl LP_NUM_THREADS=1 LIBGL_ALWAYS_SOFTWARE=1
        export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
        .venv/bin/python -B scripts/glove_story.py --movie
        ;;
    portable)
        ./run.sh glove-compact
        ./run.sh glove-bus --spiral --n 96 --seed 108700632 --jobs "$workers"
        ./run.sh glove-bus --spiral --balanced --n 96 --seed 108700632 --jobs "$workers"
        ;;
    replay)
        data=outputs/glove/clamped/preload/torsion
        for i in 0 1 2 3 4 5; do
            ./run.sh glove-compact --identified "$data/bench/unit_0$i/memory.npz" \
                --unit-seed "$((20174401 + i))" --dest "$data/replay/unit_0$i"
        done
        ;;
    develop)
        for method in margin split project; do
            short=fluid_memory
            long=holdold_memory
            if [[ $method == split ]]; then short=split_memory; long=holdout_memory; fi
            if [[ $method == project ]]; then short=project_memory; long=projectB_memory; fi
            precision_trial "$short" memory challenge 128 37913170 --"$method"
            precision_trial "$long" memory challenge 512 91136082 --"$method"
        done
        ./run.sh glove-isolation challenge --spiral memory --margin --n 512 --seed 1714207 \
            --run robust --jobs "$workers"
        ;;
    order)
        cycle_trial loops 0 32 84044673 --modes sync-sync last-thumb guard-plan
        cycle_trial direct 0 32 84044673 --fade-ms 0 --modes guard-plan --groups demo fist cylinder
        for spec in damped recover safer; do
            mode=guard-recover
            damper=1
            if [[ $spec == damped ]]; then mode=guard-plan; fi
            if [[ $spec == recover ]]; then damper=0; fi
            cycle_trial "$spec" "$damper" 32 84044673 --modes "$mode" --groups demo fist cylinder blackout passive
        done
        cycle_trial confirmed 1 64 10971544 --modes guard-recover
        cycle_trial firmcheck 1 64 10971544 --modes guard-recover --solver firmer
        ;;
    all-axes)
        ./run.sh glove-coupling --system spiral --policy anchor --run all_axes \
            --n 8 --seed 25841076 --jobs "$workers" --control balanced \
            --all-axes --damper 1 --dwell-ms 4200
        ;;
    seated)
        ./run.sh glove-coupling --system spiral --policy seated --run seated \
            --n 8 --seed 25841076 --jobs "$workers" --control balanced \
            --all-axes --damper 1 --dwell-ms 5700
        ;;
    tangent)
        ./run.sh glove-coupling --system spiral --policy tangent --run tangent \
            --n 8 --seed 25841076 --jobs "$workers" --control balanced \
            --all-axes --damper 1 --dwell-ms 5700
        ;;
    pad)
        ./run.sh glove-coupling --system spiral --policy pad --run pad \
            --n 8 --seed 25841076 --jobs "$workers" --control balanced \
            --all-axes --damper 1 --dwell-ms 5700
        ;;
    pad-local)
        ./run.sh glove-coupling --system spiral --policy pad_local --run pad_local \
            --n 8 --seed 25841076 --jobs "$workers" --control balanced \
            --all-axes --damper 1 --dwell-ms 5700
        ;;
    responses)
        ./run.sh glove-coupling --system spiral --policy seated --run responses \
            --n 8 --seed 25841076 --jobs "$workers" --control balanced \
            --all-axes --damper 1 --dwell-ms 5700 --save-response
        .venv/bin/python -B scripts/glove_response.py
        ;;
    generalize)
        for strategy in seated pad learned; do
            ./run.sh glove-coupling --system spiral --policy "$strategy" --run "unseen_$strategy" \
                --n 12 --seed 74136905 --jobs "$workers" --control balanced \
                --all-axes --both-directions --damper 1 --dwell-ms 5700
        done
        ;;
    matched)
        ./run.sh glove-support --run matched --n 32 --seconds 30 --jobs "$workers" \
            --seed 25130672 --control balanced --timed
        ;;
    bracing)
        ./run.sh glove-support --run bracing --n 32 --seconds 30 --jobs "$workers" \
            --seed 25130672 --control balanced --timed --conditions reserve brace
        ;;
    thumb)
        .venv/bin/python -B scripts/glove_thumb.py --run thumb --n 12 --seconds 30 \
            --seed 25130672 --thumb 0 50 100 --jobs "$workers"
        ;;
    duty)
        for spec in duty duty_tangent duty_long; do
            count=32
            duration=30
            solver=native
            conditions=(transfer brace off)
            if [[ $spec == duty_tangent ]]; then count=16; solver=tangent; fi
            if [[ $spec == duty_long ]]; then count=6; duration=90; conditions=(transfer); fi
            .venv/bin/python -B scripts/glove_thumb.py --run "$spec" --n "$count" \
                --seconds "$duration" --solver "$solver" --policies "${conditions[@]}" \
                --seed 8717308 --thumb 0 50 100 --jobs "$workers"
        done
        ;;
    release-dev)
        .venv/bin/python -B scripts/glove_unload.py --jobs "$workers" --n 4 --run approach
        .venv/bin/python -B scripts/glove_unload.py --jobs "$workers" --n 4 --run advance --methods advance
        ;;
    release)
        .venv/bin/python -B scripts/glove_unload.py --jobs "$workers" --n 32 --run release \
            --seed 16571093 --methods step early ramp advance short --thumb 50
        .venv/bin/python -B scripts/glove_unload.py --jobs "$workers" --n 12 --run release_sides \
            --seed 16571093 --methods step advance short --thumb 0 100
        ;;
    release-pairs)
        .venv/bin/python -B scripts/glove_unload.py --jobs "$workers" --n 32 --run release_pairs \
            --seed 99035027 --methods quick short --thumb 50 --policies transfer brace
        ;;
    reserve)
        .venv/bin/python -B scripts/glove_reserve.py --jobs "$workers" --run reserve \
            --seconds 30 --n 48 --seed 60095417
        ;;
    size-fit)
        .venv/bin/python -B scripts/glove_balance.py train --jobs "$workers"
        ;;
    size-edge)
        ./run.sh glove-compact --sizing models/glove/reserve.json \
            --dest outputs/glove/clamped/preload/torsion/fit/controller
        ;;
    size-debug)
        .venv/bin/python -B scripts/glove_balance.py counterexample --n 64 --jobs "$workers"
        ;;
    size-release)
        .venv/bin/python -B scripts/glove_balance.py release --seed 19276548 --n 64 --jobs "$workers"
        ;;
    size-motion)
        sizing=(--sizing models/glove/reserve.json --cap)
        for model in linear elastic memory; do
            precision_trial sized_"$model" "$model" challenge 512 34257931 "${sizing[@]}"
        done
        precision_trial sized_memory memory isolate 16 34257932 "${sizing[@]}"
        precision_trial sized_memory memory edge 96 34257933 "${sizing[@]}"
        precision_trial sized_memory memory dwell 1 34257934 "${sizing[@]}"
        ;;
    size-test)
        .venv/bin/python -B scripts/glove_balance.py verify --n 64 --jobs "$workers"
        for phase in tangent long off; do
            .venv/bin/python -B scripts/glove_balance.py "$phase" --n 16 --jobs "$workers"
        done
        ;;
    buffer-pilot)
        .venv/bin/python -B scripts/glove_buffer.py pilot --jobs "$workers"
        ;;
    buffer-check)
        .venv/bin/python -B scripts/glove_buffer.py confirm --jobs "$workers"
        ;;
    feed)
        .venv/bin/python -B scripts/glove_buffer_motion.py --compensate --jobs "$workers"
        ;;
    margin)
        .venv/bin/python -B scripts/glove_buffer_motion.py --jobs "$workers"
        ;;
    restore-trace)
        .venv/bin/python -B scripts/glove_restore_trace.py --capture
        .venv/bin/python -B scripts/glove_restore_trace.py
        ;;
    restore-edge|restore-guard|restore-validation|restore-rebound|restore-replicate)
        .venv/bin/python -B scripts/glove_restore.py --jobs "$workers" --phase "${1#restore-}"
        ;;
    restore-pairs)
        .venv/bin/python -B scripts/glove_restore.py --jobs "$workers"
        ;;
    mixed-restore)
        .venv/bin/python -B scripts/glove_mixed_load.py --restore --jobs "$workers"
        ;;
    mixed-review)
        .venv/bin/python -B scripts/glove_mixed_load.py --review --jobs "$workers"
        ;;
    mixed-load)
        .venv/bin/python -B scripts/glove_mixed_load.py --jobs "$workers"
        ;;
    mixed)
        .venv/bin/python -B scripts/glove_mixed.py --jobs "$workers"
        ;;
    cross6)
        .venv/bin/python -B scripts/glove_cross.py --jobs "$workers" --lead 6
        ;;
    cross)
        .venv/bin/python -B scripts/glove_cross.py --jobs "$workers"
        ;;
    path-trace)
        export MUJOCO_GL=egl LP_NUM_THREADS=1 LIBGL_ALWAYS_SOFTWARE=1
        export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
        .venv/bin/python -B scripts/glove_paths.py --trace
        .venv/bin/python -B scripts/glove_path_figure.py
        ;;
    original-paths)
        .venv/bin/python -B scripts/glove_paths.py --jobs "$workers" --stock
        ;;
    paths)
        .venv/bin/python -B scripts/glove_paths.py --jobs "$workers"
        ;;
    neighbor)
        .venv/bin/python -B scripts/glove_neighbor.py --jobs "$workers"
        ;;
    settle-tune|settle-test)
        .venv/bin/python -B scripts/glove_settle.py "${1#settle-}" --jobs "$workers"
        ;;
    reopen)
        .venv/bin/python -B scripts/glove_reopen.py --jobs "$workers"
        ;;
    end-pilot|end-pairs)
        .venv/bin/python -B scripts/glove_duration.py --study "${1/-/_}" --jobs "$workers"
        ;;
    duration)
        .venv/bin/python -B scripts/glove_duration.py --jobs "$workers"
        ;;
    size-fingers)
        for setup in plain buffered; do
            hardware=(--fitted)
            if [[ $setup == buffered ]]; then hardware+=(--buffer); fi
            for policy in seated pad; do
                ./run.sh glove-coupling --system spiral --policy "$policy" --run "${setup}_$policy" \
                    --n 12 --seed 50937417 --jobs "$workers" --control capped \
                    --all-axes --both-directions --damper 1 --dwell-ms 5700 "${hardware[@]}"
            done
        done
        ;;
    retention)
        for spec in validation validation_tangent extended; do
            count=64
            duration=30
            solver=native
            if [[ $spec == validation_tangent ]]; then count=32; solver=tangent; fi
            if [[ $spec == extended ]]; then count=0; duration=120; fi
            ./run.sh glove-support --run "$spec" --n "$count" --seconds "$duration" \
                --jobs "$workers" --seed 37159072 --control balanced --timed \
                --solver "$solver" --conditions stock transfer brace off
        done
        ;;
    fingers)
        for method in baseline anchor; do
            ./run.sh glove-coupling --system spiral --policy "$method" --run load_"$method" \
                --n 64 --seed 5913789 --jobs "$workers" --damper 1 --dwell-ms 4200
        done
        ;;
    hold)
        ./run.sh glove-support --run grip --n 32 --seconds 30 --jobs "$workers"
        ./run.sh glove-support --run nominal --n 0 --seconds 120 --jobs "$workers"
        ./run.sh glove-support --run traction --n 32 --seconds 30 --jobs "$workers" \
            --conditions stock transfer off --solver tangent
        ;;
    *) echo 'Usage: bash research/elastic/run.sh smoke|verify|stability|confirm|balance|integrated|bench|check|report|film|portable|replay|develop|order|fingers|all-axes|seated|tangent|pad|pad-local|responses|generalize|matched|bracing|retention|thumb|duty|release-dev|release|release-pairs|reserve|size-fit|size-test|size-motion|size-edge|size-debug|size-release|buffer-pilot|buffer-check|size-fingers|duration|margin|feed|end-pilot|end-pairs|reopen|settle-tune|settle-test|neighbor|paths|original-paths|path-trace|cross|cross6|mixed|mixed-load|mixed-review|mixed-restore|restore-pairs|restore-edge|restore-guard|restore-validation|restore-replicate|restore-rebound|restore-trace|hold' >&2; exit 2 ;;
esac
