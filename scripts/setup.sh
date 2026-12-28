#!/usr/bin/env bash
# Ubuntu on Moying5090. Network needed once for Python wheels and the model.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p assets .cache outputs
deps=requirements.txt
studio=0
metrology=0
for option in "$@"; do
    case "$option" in
        --train) deps=requirements-train.txt ;;
        --studio) studio=1 ;;
        --metrology) metrology=1 ;;
        *) echo "Usage: ./run.sh setup [--train] [--studio] [--metrology]" >&2; exit 2 ;;
    esac
done
commit=8007f8aba499373bf6cae0e5c2d8fd10148cae36
repo=assets/sharpa
if ! test -e "$repo"; then
    git clone --no-checkout --filter=blob:none --depth=1 https://github.com/sharpa-robotics/sharpa-urdf-usd-xml.git "$repo"
    git -C "$repo" sparse-checkout set wave_01
    git -C "$repo" fetch --depth=1 origin "$commit"
    git -C "$repo" checkout --detach "$commit"
fi
if [[ "$(git -C "$repo" rev-parse HEAD)" != "$commit" ]]; then
    echo "Expected Sharpa revision $commit. Existing checkout left untouched." >&2
    exit 1
fi
test -s "$repo/wave_01/sharpa_wave_high_fidelity/right_sharpa_wave_high_fidelity/right_sharpa_wave.xml"
test -s "$repo/wave_01/sharpa_wave_high_fidelity/left_sharpa_wave_high_fidelity/left_sharpa_wave.xml"
test -x .venv/bin/python || python3 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r "$deps"
.venv/bin/python -m pip check
if (( studio || metrology )); then
    # Blender and FCL wheels use a different Python and NumPy ABI.
    export UV_CACHE_DIR="$PWD/.cache/uv-cache" UV_PYTHON_INSTALL_DIR="$PWD/.cache/python"
    test -x .cache/tools/bin/uv || .venv/bin/python -m pip install --target .cache/tools uv==0.14.0
fi
if (( metrology )); then
    test -x .cache/metrology/bin/python || .cache/tools/bin/uv venv --python 3.11 .cache/metrology
    .cache/tools/bin/uv pip install --only-binary :all: --python .cache/metrology/bin/python numpy==1.26.4 python-fcl==0.7.0.11 cython==3.3.2
fi
if (( studio )); then
    test -x .cache/cycles/bin/python || .cache/tools/bin/uv venv --python 3.11 .cache/cycles
    .cache/tools/bin/uv pip install --python .cache/cycles/bin/python bpy==4.5.4 numpy==1.26.4
fi
