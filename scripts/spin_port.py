"""Build a self-contained NumPy package with real simulated camera inputs and reference outputs."""

import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from optics import AIM, RIG
from spin import DIR, PERIOD, ROOT, SETTLE
from spin_camera import BANDS_MM, VIEW
from spin_stop import PATH

NOTE = """# Wave 01 单目转笔控制样例

在含 NumPy 的 Python 环境执行 `python spin_example.py` 即可离线核对。
输入来自 MuJoCo 仿真。程序没有机器人通信接口，输出为 22 关节位置目标，单位为弧度。
模型尚未在硬件上标定或验证。请勿直接驱动实机。

相机为固定的 480 × 360、25 Hz RGB，图像类型为 uint8，焦距 955 像素。
`calibration.json` 记录坐标、关节名和色环轴向位置。时刻是模拟开始后的整数毫秒。
`example.npz` 只用于测试，其中含三张输入图、预期指令与起始姿势。
`spin_feedback.npz` 含位置指令模板、归一化参数和纠偏系数。
无需 MuJoCo、GPU、触觉、物体位姿或接触力。

先执行 `Agent(...).net["pre"]` 的 90 行和 `net["entry"]` 的 240 行，每行保持 2 ms。
之后在 t = 660、1140、1620 … ms 调用 `Agent.step(t, frames, stop=False)`。
frames 是以曝光时刻为键的字典，只读取 t−100、t−60、t−20 ms 三帧。
返回值依次为下一圈 240 × 22 的目标、动作编号、逐帧可用标志与预测向量。
预测向量由质心位置、指向黄端的轴向量与平移速度组成，依次为毫米、单位向量、米每秒。
调用 `stop=True` 会返回统一的 360 行收笔指令。示例中最后一行后结束。

少于两张可信帧时，预测值为 NaN。默认回到定时驱动。单独启用 `retain=True` 后，
仅在上次成功纠偏且恰好隔一圈时复用一次指令，之后仍回到定时驱动。每次独立运行请新建 Agent。
14 表示连续纠偏，15 表示复用一次。其余编号是模板下标。
`spin_roll.py` 可离线由两帧短纵纹估计轴向角速度，拒绝时返回 None。
该估计与绕指圈数是两个量，不参与电机控制。
"""


def build():
    dest = DIR / "spin-numpy.zip"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in ("spin_camera.py", "spin_roll.py", "spin_example.py"):
            (root / name).write_bytes((ROOT / "scripts" / name).read_bytes())
        (root / PATH.name).write_bytes(PATH.read_bytes())
        (root / "README.md").write_text(NOTE)
        with np.load(DIR / "feedback.npz") as z:
            idx = SETTLE + PERIOD
            np.savez_compressed(
                root / "example.npz",
                when_ms=z["exposure_ms"][0],
                rgb=z["frames"][:3],
                command_rad=z["ctrl"][idx : idx + PERIOD : 2],
                initial_hand_rad=z["qpos"][0, :22],
            )
            cal = {
                "frame": "Wave 01 wrist",
                "center_m": list(RIG[VIEW].pos),
                "target_m": AIM.tolist(),
                "world_to_camera_rows": RIG[VIEW].basis.tolist(),
                "image_wh": [480, 360],
                "focal_px": 955,
                "principal_px": [240, 180],
                "bands_mm": BANDS_MM.tolist(),
                "band_width_mm": 6,
                "joints": z["joints"].tolist(),
            }
        (root / "calibration.json").write_text(json.dumps(cal, indent=2) + "\n")
        subprocess.run([sys.executable, "spin_example.py"], cwd=root, check=True)
        with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for f in sorted(root.iterdir()):
                if f.is_file():
                    archive.write(f, f.name)
        print(dest, dest.stat().st_size, "bytes")


if __name__ == "__main__":
    build()
