#!/usr/bin/env bash
# Recreate the v4 weights in a fresh copy of the project. Training overwrites
# the corresponding files in .cache/adapt and models. Evaluation is separate.
set -euo pipefail
cd "$(dirname "$0")/.."
phase=${1:-help}
mkdir -p .cache/adapt outputs/v4/pen models
cache=.cache/adapt
device=.venv/bin/python
instructions() {
    printf '%s\n' 'Usage: ./run.sh pen-train {deps|check|main|hop|pairs|continue|response|palm|sensing|all}' \
      'For a clean training run use ./run.sh setup, then pen-train deps, then pen-train all.' \
      'Training replaces the selected checkpoints. Evaluate in a new folder when changing weights.'
}
case "$phase" in
    help|--help|-h) instructions; exit 0 ;;
    deps)
        exec "$device" -m pip install --only-binary=:all: --target "$cache/cpu" \
            --index-url https://download.pytorch.org/whl/cpu 'torch==2.12.1+cpu' ;;
    check|main|hop|pairs|continue|response|palm|sensing|all) ;;
    *) instructions >&2; exit 2 ;;
esac
PYTHONPATH="$cache/cpu${PYTHONPATH:+:$PYTHONPATH}" "$device" -c 'import torch,numpy,mujoco; print("PyTorch",torch.__version__,"NumPy",numpy.__version__,"MuJoCo",mujoco.__version__)'
test -s models/spin_feedback.npz
test -s models/spin_0.npz
if [[ "$phase" == check ]]; then exit 0; fi
run_stage() {
    local log=$1
    shift
    ./run.sh "$@" 2>&1 | tee "$cache/$log.log"
}
freeze_weight() {
    cp "$cache/$1.npz" "models/$2.npz"
}
if [[ "$phase" == main || "$phase" == all ]]; then
    run_stage teacher0 pen-catch
    run_stage stage1 pen-rl
    run_stage stage2 pen-memory
    run_stage turn pen-turn
    run_stage regrasp pen-release
    run_stage closed2 pen-memory --init regrasp --out closed2 --jobs 8 --seed 3284172
    run_stage follow pen-follow --source regrasp --jobs 7
    ./run.sh pen-bench freeze --closed '' --model models/pen_open.npz
    ./run.sh pen-bench freeze --closed closed2 --follow follow
    run_stage early pen-pretrain
    freeze_weight early pen_balance
    run_stage lag_train pen-delay-train
fi
if [[ "$phase" == hop || "$phase" == all ]]; then
    run_stage hop pen-hop
    run_stage hop2 pen-memory --init hop --out hop2 --jobs 7 --seed 4813911
    run_stage hop_follow pen-follow --source hop --out hop_follow --jobs 6 --seed 673781
    ./run.sh pen-bench freeze --closed hop2 --follow hop_follow --model models/pen_hop.npz
fi
if [[ "$phase" == pairs || "$phase" == all ]]; then
    run_stage upper0 pen-catch --upper --seed 651471 --out upper0 --jobs 9
    run_stage upper1 pen-rl --upper --seed 813221 --init upper0 --out upper1 --jobs 10
    run_stage upperturn pen-turn --init upper1 --out upperturn --jobs 10 --seed 5168503
    run_stage upper2 pen-memory --init upper1 --out upper2 --jobs 8 --seed 714551
    ./run.sh pen-pairs --freeze
    run_stage upperclose pen-release --init upper1 --out upperclose --jobs 8 --seed 16640581
    run_stage upper3 pen-memory --init upperclose --out upper3 --jobs 5 --seed 2698354
    run_stage upperfollow pen-follow --init upperturn --source upperclose --out upperfollow --seed 15177961 --jobs 6
    run_stage upperbal pen-pretrain --upper --jobs 4 --out upperbal --seed 77148038
    ./run.sh pen-mixed --freeze
fi
if [[ "$phase" == continue || "$phase" == all ]]; then
    run_stage latebank pen-bank
    run_stage resume pen-resume --jobs 6
    freeze_weight resume pen_resume
    run_stage steady_full pen-steady --jobs 6 --snapshot 220 --out steady_full
    freeze_weight steady_full pen_steady
fi
if [[ "$phase" == response || "$phase" == all ]]; then
    run_stage descriptor pen-characterize
    freeze_weight descriptor pen_descriptor
    run_stage complete pen-complete
    freeze_weight complete pen_complete
fi
if [[ "$phase" == palm || "$phase" == all ]]; then
    run_stage toss toss-train
    freeze_weight toss pen_toss
    run_stage toss_high toss-train --spin-weight 9 --angle 56 --iters 440 --jobs 8 --out toss_high --seed 942581
    freeze_weight toss_high pen_toss_high
    run_stage toss_restore toss-train --home toss --out toss_restore --jobs 6 --seed 44632871 --iters 550 --snapshot 310
    freeze_weight toss_restore_310 pen_toss_home
    run_stage toss_probe toss-train --home toss_restore_310 --angle 20 --spin-weight 5.8 --iters 480 --jobs 7 --out toss_probe --seed 7813239
    freeze_weight toss_probe pen_toss_probe
    run_stage anchor toss-align
    freeze_weight anchor pen_toss_anchor
    run_stage toss_robust toss-robust
    freeze_weight toss_robust pen_toss_robust
    run_stage land toss-secure
    freeze_weight land pen_toss_land
    run_stage toss_chain toss-chain
    freeze_weight toss_chain pen_toss_chain
    run_stage toss_sweep toss-chain --start models/pen_toss_chain.npz --sweep 14 --seed 718663 --jobs 6 --out toss_sweep
    freeze_weight toss_sweep pen_toss_sweep
    run_stage toss_tail toss-chain --start models/pen_toss_chain.npz --tail --iters 960 --seed 8134567 --jobs 5 --out toss_tail
    freeze_weight toss_tail pen_toss_tail
    run_stage toss_arc toss-chain --start models/pen_toss_sweep.npz --arc 23 --iters 945 --seed 7170611 --jobs 5 --out toss_arc
    freeze_weight toss_arc pen_toss_arc
    run_stage toss_rotate toss-rotate
    freeze_weight toss_rotate pen_toss_rotate
    run_stage toss_cradle toss-cradle
    freeze_weight toss_cradle pen_toss_cradle
    run_stage toss_decide toss-decide-train
    run_stage toss_turnback toss-chain --angle 18 --seed 679945 --jobs 6 --out toss_turnback
    freeze_weight toss_turnback pen_toss_turnback
fi
if [[ "$phase" == sensing || "$phase" == all ]]; then
    run_stage id toss-identify
    run_stage home_id toss-identify --home --seed 613539
    run_stage probe_id toss-identify --probe --seed 9485532
    run_stage toss_read toss-read
    run_stage toss_sweep_read toss-read --model models/pen_toss_sweep.npz --out models/pen_toss_sweep_read.npz --seed 545346 --jobs 4
    # The predictor scores against the retained images of these three modes.
    ./run.sh toss-series
    run_stage forecast toss-forecast
fi
