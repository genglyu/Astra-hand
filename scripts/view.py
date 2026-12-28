"""Interactive replay, including the pen's full 6-DoF orientation."""

import argparse
import json
import threading
import time

import mujoco as mj
import mujoco.viewer
import numpy as np
from demo import OUT, model
from fruit import specimen
from markers import mark, prop_mark
from scipy.spatial.transform import Rotation

STAGE = ("walk", "toss", "prop", "cards", "snap", "poker")
PENS = ("upper", "lower", "feedback", "endurance")


def play(task, trial, speed, once, version=""):
    item = task in ("ball", "apple")
    marked = item or task == "weighted"
    folder = OUT / "trial" if trial else (OUT / "v3" if marked or version else OUT)
    folder = folder / version
    if task in PENS:
        folder = OUT / "v3" / "spin"
    elif task in STAGE:
        folder = OUT / "v3" / (task if task in ("snap", "poker") else "tricks")
    source = folder / f"{task}.npz"
    insert_mm = (
        json.loads(source.with_suffix(".json").read_text())["insert_offset_mm"]
        if task == "weighted"
        else None
    )
    if task in PENS:
        from optics import paint
        from spin import make

        m = make()
        m.geom("barrel").rgba[:] = [0.09, 0.11, 0.15, 1.0]
    elif task in ("snap", "poker"):
        from snap_play import CONTROL, material

        path = source if task == "poker" else CONTROL
        with np.load(path) as f:
            cfg = {
                k: f[k]
                for k in f.files
                if k
                in (
                    "eye",
                    "R",
                    "c",
                    "size",
                    "mass",
                    "dt",
                    "friction",
                    "grip",
                    "torsion",
                    "roll",
                )
            }
            m = material(cfg)
    elif task in STAGE:
        from tricks import specimen as stage_model

        m = stage_model(task)
    else:
        m = specimen(task) if item else model(slug_mm=insert_mm)
    with np.load(source) as states:
        q = states["qpos"]
        dt = float(states["dt"]) if "dt" in states else 0.001
        if task == "poker":
            dt = 0.001
        tags = task == "apple" and "camera_px" in states
    d = mj.MjData(m)
    aim = [0.012, 0.012, 0.105]
    az = 220
    elevation = -48 if item else -21
    distance = 0.285 if item else 0.37
    if task in STAGE:
        if task == "walk":
            from tricks import LOCAL

            rot = Rotation.from_matrix(LOCAL)
            aim = [0.0, 0.107, 0.032]
            az = 101
            elevation = -55
            distance = 0.247
        elif task == "poker":
            rot = Rotation.from_euler("x", 90, degrees=True)
            aim = rot.apply((cfg["c"] + cfg["R"] @ np.array([7.0, 12.0, -1.0])) * 0.001)
            forward = aim - rot.apply(cfg["eye"])
            distance = float(np.linalg.norm(forward))
            az = float(np.degrees(np.arctan2(forward[1], forward[0])))
            elevation = float(np.degrees(np.arcsin(forward[2] / distance)))
            m.vis.global_.fovy = float(np.degrees(2 * np.arctan2(0.078, distance)))
        elif task == "snap":
            rot = Rotation.from_euler("x", 90, degrees=True)
            aim = [0.068, -0.104, 0.018]
            distance = 0.266
            az = 79
            elevation = -26
        else:
            rot = Rotation.from_euler("y", -90, degrees=True)
            aim = [-0.112, 0.0, 0.038 if task == "cards" else 0.075]
            az = 96
            elevation = -71 if task == "cards" else -24
            distance = 0.32 if task != "prop" else 0.48
        m.body("right_hand_C_MC").quat[:] = rot.as_quat(scalar_first=True)
        for j in range(22, m.nq, 7):
            q[:, j : j + 3] = rot.apply(q[:, j : j + 3])
            q[:, j + 3 : j + 7] = (
                rot * Rotation.from_quat(q[:, j + 3 : j + 7], scalar_first=True)
            ).as_quat(scalar_first=True)
    elif task in PENS:
        aim = [0.012, -0.004 if task != "upper" else 0.01, 0.116]
        az = 126 if task != "upper" else 230
    if task == "flip" or item:
        rot = Rotation.from_euler("y", -90, degrees=True)
        m.body("right_hand_C_MC").quat[:] = rot.as_quat(scalar_first=True)
        q[:, 22:25] = rot.apply(q[:, 22:25])
        q[:, 25:] = (rot * Rotation.from_quat(q[:, 25:], scalar_first=True)).as_quat(
            scalar_first=True
        )
        aim = [-0.115, 0.0, 0.066]
        az = 23
        if item:
            aim = [-0.067, 0, 0.046]
            az = 55
    d.qpos[:] = q[0]
    mj.mj_forward(m, d)
    m.vis.headlight.ambient[:] = 0.46
    m.vis.headlight.diffuse[:] = 0.65
    # launch_passive starts a daemon on Linux. Its context manager requests
    # shutdown but GLFW must stay alive until that render thread has exited.
    before = set(threading.enumerate())
    with mujoco.viewer.launch_passive(
        m, d, show_left_ui=False, show_right_ui=False
    ) as viewer:
        renderers = [
            th
            for th in threading.enumerate()
            if th not in before and th.daemon and "_launch_internal" in th.name
        ]
        with viewer.lock():
            viewer.opt.geomgroup[3] = 0
            viewer.cam.lookat[:] = aim
            viewer.cam.distance = distance
            viewer.cam.elevation = elevation
            viewer.cam.azimuth = az
        begin = time.perf_counter()
        while viewer.is_running():
            tick = int((time.perf_counter() - begin) * speed / dt)
            if once and tick >= len(q):
                break
            i = tick % len(q)
            with viewer.lock():
                d.time = i * dt
                d.qpos[:] = q[i]
                mj.mj_forward(m, d)
                if task in PENS:
                    viewer.user_scn.ngeom = 0
                    paint(viewer.user_scn, q[i], True, dense=True)
                elif task in STAGE:
                    viewer.user_scn.ngeom = 0
                    prop_mark(viewer.user_scn, q[i], task, m.geom_size[-1])
                elif marked:
                    viewer.user_scn.ngeom = 0
                    mark(viewer.user_scn, q[i], task, insert_mm, tags=tags)
            viewer.sync()
            time.sleep(0.008)
    for thread in renderers:
        thread.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "task",
        choices=["charge", "flip", "weighted", "ball", "apple", *PENS, *STAGE],
        default="charge",
        nargs="?",
    )
    parser.add_argument("--trial", action="store_true")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--speed", type=float, default=0.35)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--simple", action="store_true")
    group.add_argument("--five", action="store_true")
    group.add_argument("--economy", action="store_true")
    args = parser.parse_args()
    if args.trial and args.task in PENS + STAGE:
        parser.error("No --trial recording for this task")
    if args.economy and (args.trial or args.task not in ("ball", "apple")):
        parser.error("Use --economy with a standard ball or apple recording")
    if args.five and (args.trial or args.task != "apple"):
        parser.error("Use --five with a standard apple recording")
    if args.simple and (args.trial or args.task not in ("flip", "ball", "apple")):
        parser.error("Use --simple with a standard flip, ball or apple recording")
    if not np.isfinite(args.speed) or args.speed <= 0:
        parser.error("Expected a positive speed")
    play(
        args.task,
        args.trial,
        args.speed,
        args.once,
        "economy"
        if args.economy
        else "five"
        if args.five
        else ("simple" if args.simple else ""),
    )
