#!/usr/bin/env bash
# CPU tests. No simulation logs or USD/Isaac installation required on a clean clone.
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=.venv/bin/python
jobs=${JOBS:-4}
function evaluate_position {
    "$py" scripts/glove_precision.py "$1" --jobs "$jobs" --n "$2" --version "$3" --seed "$4"
}
function evaluate_grip {
    "$py" scripts/glove_contact.py "$1" --jobs "$jobs" --seed 134398 --n 64
}
case "${1:-all}" in
    all)
        for phase in test tracking contact audit export packets report; do "$0" "$phase"; done ;;
    test) "$py" scripts/glove_test.py -v ;;
    tracking)
        evaluate_position delay 42 v2 943051
        evaluate_position nominal 1 blind 943051
        evaluate_position short 320 blind 4823342
        evaluate_position edge 160 blind 4825789
        evaluate_position challenge 160 blind 91647287
        evaluate_position delay 42 blind 943051 ;;
    contact)
        for phase in empty bench long balance paired trim powered restore staged; do evaluate_grip "$phase"; done
        "$py" scripts/glove_contact.py confirm --jobs "$jobs" --n 96 --seed 88133944 ;;
    audit) "$py" scripts/glove_audit.py ;;
    export) "$py" scripts/glove_export.py ;;
    packets) "$py" scripts/glove_bus.py --jobs "$jobs" --n 96 ;;
    report) "$py" scripts/glove_report.py ;;
    film) ./run.sh glove-film ;;
    *) echo "Usage: ./run.sh glove-evaluate [all|test|tracking|contact|audit|export|packets|report|film]" >&2; exit 2 ;;
esac
