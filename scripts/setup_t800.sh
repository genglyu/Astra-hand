#!/usr/bin/env bash
# Fetch only the original T800 Pro with the movable wrists and native hands.
set -euo pipefail
cd "$(dirname "$0")/.."
commit=c392a4dc95e3666db7fc746f3c4c3cd0e2dedb5e
repo=assets/engineai
model=t800pro/t800pro_43dof
mkdir -p assets
if [[ ! -e $repo ]]; then
    git clone --depth=1 --no-checkout --filter=blob:none https://github.com/engineai-robotics/engineai_robotics_description.git "$repo"
    git -C "$repo" sparse-checkout set "$model"
    if [[ $(git -C "$repo" rev-parse HEAD) != "$commit" ]]; then
        git -C "$repo" fetch --depth=1 --filter=blob:none origin "$commit"
    fi
    git -C "$repo" checkout --detach "$commit"
fi
if [[ $(git -C "$repo" rev-parse HEAD) != "$commit" ]]; then
    echo "Expected EngineAI revision $commit. Existing checkout left untouched." >&2
    exit 1
fi
test -s "$repo/$model/urdf/serial_t800pro.urdf"
test -s "$repo/$model/meshes/LINK_WRIST_PITCH_R.obj"
echo "T800 Pro 43 DOF $commit"
