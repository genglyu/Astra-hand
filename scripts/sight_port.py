"""Export and verify the standalone NumPy inference path on actual RGB frames."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import json
import subprocess
import sys
import zipfile
from time import perf_counter_ns

import numpy as np
from camera_edge import CameraPolicy
from edge import COLS, GATES, load
from hand import ROOT
from optics import Renderer
from sight_eval import DEST, stats
from sight_loop import run_feedback
from sight_policy import NET, schedule
from weighted import OUTPUT, build

PROFILES = ("mono25", "mono50", "outer50", "rig")
EXPORT = ROOT / ".cache" / "sight" / "portable"


def export(mode, net):
    selected = {k: a for k, a in net.items() if k.startswith((mode, "bank"))}
    with np.load(OUTPUT / "weighted.npz") as src:
        selected["base"] = src["ctrl"][::2].copy()
        selected["joints"] = src["joints"]
    selected.update(mode=mode, gates=GATES, cols=COLS)
    for g in range(len(GATES)):
        selected[f"frames{g}"] = np.array(
            [(c, t) for c, ts in schedule(mode, g).items() for t in ts]
        )
    path = EXPORT / (mode + ".npz")
    np.savez_compressed(path, **selected)
    return path


def evaluate(mode, rig, net):
    m = build()
    raw = {}
    result, trace = run_feedback(
        rig, m, net, mode, np.zeros(5), 812446, save_pixels=raw
    )
    gold = trace["ctrl"][::2]
    if mode == "mono25":
        np.savez_compressed(EXPORT / "frames.npz", expected_commands=gold, **raw)
    path = export(mode, net)
    policy = CameraPolicy(path)
    sample = []
    inference = []
    for _ in range(12):
        policy.next_gate = 0
        policy.targets[:] = policy.net["base"]
        gates = []
        for t in policy.gates:
            for c, s in reversed(policy.required[t]):
                start = perf_counter_ns()
                policy.ingest(
                    int(c), int(s), raw[f"rgb_{c}_{s}"], raw.get(f"depth_{c}_{s}")
                )
                sample.append((perf_counter_ns() - start) / 1000)
            start = perf_counter_ns()
            state = policy.step(t)
            inference.append((perf_counter_ns() - start) / 1000)
            gates.append(state)
        assert [r["choice"] for r in gates] == result["choices"]
        np.testing.assert_allclose(
            [r["center_m"] for r in gates],
            trace["predicted_state"][:, :3],
            rtol=0,
            atol=1e-7,
        )
        np.testing.assert_array_equal(policy.targets, gold)
    fallback = CameraPolicy(path)
    for t in GATES:
        assert fallback.step(t)["missing"]
    np.testing.assert_array_equal(fallback.targets, policy.net["base"])
    return {
        "bytes": path.stat().st_size,
        "steps": gates,
        "passed": result["passed"],
        "turns": result["turns"],
        "commands_checked": int(gold.size),
        "extract_us_p50_p95": stats(sample),
        "step_us_p50_p95": stats(inference),
    }


def main():
    EXPORT.mkdir(parents=True, exist_ok=True)
    DEST.mkdir(parents=True, exist_ok=True)
    rig = Renderer()
    net = load(NET)
    try:
        data = {mode: evaluate(mode, rig, net) for mode in PROFILES}
    finally:
        rig.close()
    for name in ["camera_edge.py", "optics.py", "sight.py"]:
        (EXPORT / name).write_bytes((ROOT / "scripts" / name).read_bytes())
    subprocess.run([sys.executable, "camera_edge.py"], cwd=EXPORT, check=True)
    for path in (DEST / "edge.json", EXPORT / "validation.json"):
        path.write_text(json.dumps(data, indent=1) + "\n")
    (EXPORT / "README.md").write_text("""# 偏重笔的相机控制小模型

在解压目录里用 Python 3.11 或以上版本运行 `python camera_edge.py`。仅依赖 NumPy。程序用八幅已录制的 RGB 图像，离线核对四次选择与全部关节目标。程序不连接硬件。

`mono25.npz` 对应单目 25 fps。`mono50.npz` 对应 50 fps。`outer50.npz` 使用头部与侧面的 50 fps RGB。`rig.npz` 使用两个近腕 RGB 与头部 RGB-D。视角顺序和参数见 optics.py 的 RIG。图像尺寸 480×360，8 位 RGB，深度单位为米。采集时刻使用与操作开始同步的整数毫秒。所有机位均在固定手腕坐标系下标定。

导入 `CameraPolicy` 后，按 `policy.required[t]` 的清单调用 `ingest(view, stamp, rgb, depth)`，到各决策时刻依次调用 `step(t)`。输出笔心位置、从蓝端指向黄端的单位方向和动作编号。若缺少完整帧，当前片段保持默认时序并返回 missing 标志。实物实验须另设失效保护。推断未使用触觉、关节读数或物体位姿真值。

`targets` 存放仿真用的 22 关节目标，顺序由模型里的 joints 给出，每 2 毫秒一行，单位为弧度。只在 460、740、920、1100 毫秒更新从该时刻开始的六列。该模型只适用于固定的偏重笔、预设握位、视角、光照与运动时序，未经实物验证。仿真目标未做实机电机映射。示例帧来自标称场景，无额外检测噪声。

validation.json 给出四种配置在开发主机上的样例核对。计时将单幅图的颜色提取和一次决策分开，不包含曝光、传输、控制总线及硬件执行时间。
""")
    path = DEST / "camera-numpy.zip"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as out:
        for item in sorted(EXPORT.iterdir()):
            if item.is_file() and item.suffix in (".py", ".json", ".npz", ".md"):
                out.write(item, "camera-numpy/" + item.name)
    print(path, path.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
