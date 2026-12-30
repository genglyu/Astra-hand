#!/usr/bin/env bash
# Prepare local builds from immutable Git snapshots. Existing builds stay in place.
set -euo pipefail

cd "$(dirname "$0")/.."
source_dir=$PWD
framework=$(cd ../weftlark && pwd)
primary=79f14298b9327cd5d3a7101b042f366b62ebdef9
supplement=5799c4bb3d83c341eb3f3144d5fffab7b86b0bb4
guard=4f6a33b8ce8f8643c94a452f8c6b3e45b5125e70
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --prepare ) ]]; then
    echo 'usage: bash scripts/thumb_defer_reproduce.sh [--prepare]' >&2
    exit 2
fi
if [[ -d .venv/bin ]]; then export PATH="$PWD/.venv/bin:$PATH"; fi
if [[ -f "$framework/build/rust/env" ]]; then source "$framework/build/rust/env"; fi
unset CARGO_TARGET_DIR
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl
test "$(git -C assets/sharpa rev-parse HEAD)" = 8007f8aba499373bf6cae0e5c2d8fd10148cae36
mkdir -p outputs
run=$(mktemp -d "$PWD/outputs/held-review.XXXXXXXX")
hand=$(git rev-parse HEAD)
printf 'Astra-hand %s\nDirectory %s\n' "$hand" "$run"

build_edition() {
    local folder=$1 core=$2 protocol
    shift 2
    protocol=$(git -C "$framework" rev-parse "$core:protocol")
    printf '%s %s\n' "$core" "$protocol"
    mkdir -p "$folder/weftlark/protocol" "$folder/Astra-hand"
    git -C "$framework" archive "$core" | tar -xC "$folder/weftlark"
    git -C "$framework/protocol" archive "$protocol" | tar -xC "$folder/weftlark/protocol"
    (cd "$folder/weftlark" && cargo build --locked --offline --release -j 2 "$@")
    if [[ "$core" != "$guard" ]]; then
        git archive "$hand" deploy/thumb_gate | tar -xC "$folder/Astra-hand"
        (cd "$folder/Astra-hand/deploy/thumb_gate" && cargo build --locked --offline --release && cargo test --locked --offline)
    fi
}
build_edition "$run/base" "$primary" --bin weftlark-learn --bin weftlark-capability
build_edition "$run/use" "$supplement" --bin weftlark-use
build_edition "$run/guard" "$guard" --bin weftlark-use
cd "$source_dir"
git archive "$hand" controls scripts reports/pen | tar -xC "$run/base/Astra-hand"
cd "$run/base/Astra-hand"
mkdir -p assets
ln -s "$source_dir/assets/sharpa" assets/sharpa
export WEFTLARK_ROOT="$run/base/weftlark"
export PYTHONPATH="$WEFTLARK_ROOT:scripts"
python -B scripts/thumb_relook_fast.py
printf 'Work in %s\n' "$PWD"
if [[ $# -eq 1 ]]; then exit 0; fi
python -B scripts/thumb_defer_verify.py --physics
python -B scripts/thumb_interrupt_evidence.py --verify --physics
python -B scripts/thumb_notice.py --verify
python -B scripts/thumb_signal_verify.py --physics
python -B scripts/thumb_signal_examples.py --verify
python -B scripts/thumb_signal_nonzero.py --verify --physics
python -B scripts/thumb_notice_evidence.py --verify --physics
python -B scripts/thumb_notice_verify.py --verify
python -B scripts/thumb_notice_alias.py 632 --verify
python -B scripts/thumb_notice_alias.py 634 --verify
python -B scripts/thumb_slots_evidence.py --physics --verify
python -B scripts/thumb_slots_route.py --physics --verify
python -IBS scripts/thumb_slots_claims.py --verify
python -B scripts/thumb_slots_claims.py --source --verify
python -B scripts/thumb_defer_page.py --verify
python -B scripts/thumb_interrupt_page.py --verify
export WEFTLARK_ROOT="$run/use/weftlark"
export PYTHONPATH="$WEFTLARK_ROOT:scripts"
python -B scripts/thumb_slots_use.py --verify
export WEFTLARK_ROOT="$run/guard/weftlark"
export PYTHONPATH="$WEFTLARK_ROOT:scripts"
python -B scripts/thumb_slots_guard.py --verify
printf 'Verified %s in %s\n' "$hand" "$run"
