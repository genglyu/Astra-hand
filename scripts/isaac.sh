#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
image=nvcr.io/nvidia/isaac-sim:6.3.0
mode=${1:-probe}
case "$mode" in
  probe) transfer= ;;
  transfer) transfer=charge; test -f outputs/charge.npz || .venv/bin/python scripts/demo.py charge ;;
  *) echo "Use probe or transfer" >&2; exit 2 ;;
esac
mkdir -p .cache/{kitcache,kitlogs,kitdata,isaac} outputs/isaac
for dir in .cache/{kitcache,kitlogs,kitdata,isaac} outputs/isaac; do
    setfacl -m u:1234:rwx,d:u:1234:rwx,d:u:"$(id -u)":rwx "$dir"
done
docker run --rm --pull=never --network none --gpus device=0 \
    --shm-size=1g -e TRANSFER="$transfer" -e NVIDIA_DRIVER_CAPABILITIES=all -e ACCEPT_EULA=Y -e OMNI_KIT_ACCEPT_EULA=YES -e PRIVACY_CONSENT=N \
    -e OMNI_CLIENT_DISABLE_HUB=1 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e PYTHONUNBUFFERED=1 \
    -v "$PWD/.cache/kitcache:/isaac-sim/kit/cache" -v "$PWD/.cache/kitlogs:/isaac-sim/kit/logs" \
    -v "$PWD/.cache/kitdata:/isaac-sim/kit/data" -v "$PWD/.cache/isaac:/isaac-sim/.cache" \
    -v "$PWD/outputs:/reference:ro" -v "$PWD/scripts:/scripts:ro" -v "$PWD/assets/sharpa/wave_01:/wave_01:ro" -v "$PWD/outputs/isaac:/out" \
    --entrypoint ./python.sh "$image" /scripts/isaac_scene.py >".cache/isaac-$mode.log" 2>&1 || {
        tail -n 24 ".cache/isaac-$mode.log" >&2
        exit 1
    }
if grep -q '\[Error\]' ".cache/isaac-$mode.log"; then
    grep -m 4 '\[Error\]' ".cache/isaac-$mode.log" >&2
    exit 1
fi
grep '^WAVE01 ' ".cache/isaac-$mode.log"
