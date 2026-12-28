"""Interactive desktop replay of measured whole-body trials. Drag to orbit, space to pause."""

import argparse
import os
import threading
import time

os.environ.setdefault("MUJOCO_GL", "glfw")
import mujoco as mj
import mujoco.viewer
import numpy as np
from chop_views import PROFILES
from markers import mark, prop_mark
from optics import paint
from t800_model import OUT, TASKS, build
from t800_trial import AUDIENCE, HAND

CHOP_TASKS = ("chop", *PROFILES[1:])
DUAL = ("dualleft", "dualright", "passleft", "passright", "roundtrip")
MAGIC = (
    *DUAL,
    "rise",
    "guidedrise",
    "wristrise",
    "drop",
    "leveldrop",
    "catchdrop",
    "lowdrop",
    "peekdrop",
    "widedrop",
    "palmdrop",
    "wristdrop",
    "delayed",
    "cups",
    "nailpick",
    "edgepick",
    "scanpick",
    "pinch",
)
TASKS_VIEW = (*TASKS[1:], *CHOP_TASKS, "stereo", "mono", "pen100", *MAGIC)


def scene(task, *, low=False, single=False):
    if low:
        from magic_render import assembly
        from wrist_transfer import FILE

        m = assembly(task, low=True)[0]
        with np.load(FILE) as src:
            q = src[task + "_pose_1ms"]
        assert q.shape[1] == m.nq
        return m, q, 0.001, task
    chop = task in CHOP_TASKS
    name = {"stereo": "loop_stereo100", "mono": "loop_mono100", "chop": "pick"}.get(
        task, task
    )
    folder = OUT.parent / "standard" if chop else OUT
    if task in MAGIC:
        folder = OUT.parent / "magic"
    paired = (
        not single
        and task in (*TASKS[1:], "pen100")
        and (OUT / "paired" / (name + ".npz")).is_file()
    )
    if paired:
        folder = OUT / "paired"
    origin = folder / (name + ".npz")
    with np.load(origin) as z:
        q = z["qpos"]
        dt = float(z["dt"])
        if task in MAGIC:
            from magic_render import assembly

            m = assembly(task)[0]
        elif chop:
            from chop_model import model

            if "grid_x" in z:
                from chop_mat_model import PaddedBench

                m = PaddedBench.replay(z).visual()
            elif "B" in z:
                from chop_pickup_plan import scene as tabletop

                m = tabletop(
                    z["table"], z["B"], z["center"], True, facets=z.get("facets_mm")
                )
            else:
                m = model(True, True, table=z["table"], target=z["center"])
            if task in ("slip", "steady"):
                from chop_slip import MU

                m.geom("morsel").friction[0] = MU
        else:
            task = "pen" if task in ("stereo", "mono", "pen100") else task
            m = build(task, True, dual=paired)
    assert q.shape[1] == m.nq
    m.vis.headlight.ambient[:] = 0.46
    m.vis.headlight.diffuse[:] = 0.62
    m.vis.map.znear = 0.012
    if task == "pen":
        m.geom("barrel").rgba[:] = [0.115, 0.135, 0.15, 1.0]
    return m, q, dt, task


def decorate(scn, m, task, pose):
    if task in MAGIC:
        return
    if m.nu == 73:
        from t800_dual import RH

        q = np.r_[pose[RH], pose[73:]]
    else:
        q = np.r_[pose[HAND], pose[58:]]
    if task == "pen":
        paint(scn, q, True, dense=True)
    if task in ("poker", "walk", "toss"):
        prop_mark(scn, q, task, m.geom_size[-1])
    if task in ("ball", "apple"):
        mark(scn, q, task)


def camera(cam, m, task, view, q):
    if view in ("wrist", "wrist-left", "wrist-right"):
        from wrist_sensor import CAM, LEFT_CAM

        left = view == "wrist-left" or (
            view == "wrist" and task in ("dualleft", "passleft", "roundtrip")
        )
        cid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_CAMERA, LEFT_CAM if left else CAM)
        if cid < 0:
            raise ValueError("No wrist module on " + task)
        m.vis.map.znear = 0.001
        cam.type = mj.mjtCamera.mjCAMERA_FIXED
        cam.fixedcamid = cid
        return
    if task == "pinch":
        if view in ("left", "right"):
            raise ValueError("Fixed Wave has no T800 eyes")
        cam.type = mj.mjtCamera.mjCAMERA_FREE
        cam.azimuth = 156.0
        cam.elevation = -13.0
        cam.distance = 0.215 if view == "close" else 0.46
        cam.lookat[:] = [0.084, 0.033, 0.123]
        return
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.azimuth = 183.0
    cam.elevation = -8.0
    cam.distance = 1.58
    cam.lookat[:] = [0.15, -0.13, 1.38]
    if view == "wide":
        cam.distance = 2.86
        cam.lookat[:] = [0.15, -0.09, 0.98]
    elif view == "close":
        offset = 73 if m.nu == 73 else 58
        xyz = q[:, offset : offset + 3]
        cam.lookat[:] = (xyz.min(0) + xyz.max(0)) * 0.5
        cam.distance = 0.53
        if task in MAGIC:
            if task == "roundtrip":
                cam.lookat[:] = [0.447, 0.02, 1.319]
                cam.elevation = -9.0
                cam.azimuth = 246.0
                cam.distance = 0.30
            elif task in ("passleft", "passright"):
                cam.lookat[:] = [0.442, 0.02 if task == "passleft" else -0.02, 1.32]
                cam.elevation = -20.0
                cam.azimuth = 201.0 if task == "passleft" else 159.0
                cam.distance = 0.48
            elif task in DUAL:
                cam.lookat[:] = [0.43, 0.0, 1.34]
                cam.elevation = -43.0
                cam.azimuth = 188.0 if task == "dualleft" else 172.0
                cam.distance = 0.58
            elif task in (
                "drop",
                "leveldrop",
                "catchdrop",
                "lowdrop",
                "peekdrop",
                "widedrop",
                "palmdrop",
                "wristdrop",
                "delayed",
            ):
                cam.lookat[:] = [0.433, -0.016, 1.354]
                cam.elevation = -39.0
                cam.azimuth = 176.0
                cam.distance = 0.57
            elif task in ("rise", "guidedrise", "wristrise"):
                cam.lookat[:] = [0.459, -0.118, 1.249]
                cam.distance = 0.315
            elif task == "cups":
                cam.lookat[:] = [0.47, -0.29, 1.186]
                cam.azimuth = 120.0
                cam.elevation = -20.0
                cam.distance = 0.39
            else:
                cam.lookat[2] += 0.012
                cam.elevation = -16.0
                cam.azimuth = 98.0 if task == "nailpick" else 74.0
                cam.distance = 0.29
        elif task == "poker":
            ray = cam.lookat - AUDIENCE
            cam.distance = np.linalg.norm(ray)
            cam.azimuth = np.degrees(np.arctan2(ray[1], ray[0]))
            cam.elevation = np.degrees(np.arcsin(ray[2] / cam.distance))
            m.vis.global_.fovy = 12.0
        elif task in (
            "selfserve",
            "flick",
            "runner",
            "registered",
            "hard",
            "guided",
            "sorted",
            "centered",
            "raised",
            "forward",
        ):
            cam.azimuth = 222.0
            cam.elevation = -27.0
            cam.distance = 0.72
            cam.lookat[:] = [0.425, -0.364, 1.158]
        elif task in CHOP_TASKS:
            cam.azimuth = 259.0
            cam.elevation = -14.0
            cam.distance = 0.57
        elif task in ("walk", "toss"):
            cam.elevation = -49.0
            cam.azimuth = 166.0
            cam.distance = 0.51 if task == "walk" else 0.64
        elif task == "pen":
            cam.azimuth = 240.0
            cam.elevation = -12.0
            cam.distance = 0.47
    elif view in ("left", "right"):
        cam.type = mj.mjtCamera.mjCAMERA_FIXED
        cam.fixedcamid = m.camera("o2s_" + view + "_rgb").id


def play(task, view="close", speed=1.0, once=False, *, low=False, single=False):
    m, q, dt, kind = scene(task, low=low, single=single)
    show(m, q, dt, kind, view, speed, once)


def show(m, q, dt, kind, view="close", speed=1.0, once=False):
    d = mj.MjData(m)
    d.qpos[:] = q[0]
    mj.mj_forward(m, d)
    before = set(threading.enumerate())
    paused = threading.Event()

    def key(code):
        if code == 32:
            if paused.is_set():
                paused.clear()
            else:
                paused.set()

    camera(mj.MjvCamera(), m, kind, view, q)
    with mujoco.viewer.launch_passive(
        m, d, key_callback=key, show_left_ui=False, show_right_ui=False
    ) as viewer:
        renderers = [
            th
            for th in threading.enumerate()
            if th not in before and th.daemon and "_launch_internal" in th.name
        ]
        with viewer.lock():
            viewer.opt.geomgroup[3:] = 0
            viewer.opt.sitegroup[:] = 0
            camera(viewer.cam, m, kind, view, q)
        cursor = 0.0
        prev = time.perf_counter()
        while viewer.is_running():
            stamp = time.perf_counter()
            if not paused.is_set():
                cursor += (stamp - prev) * speed / dt
            prev = stamp
            i = min(int(cursor), len(q) - 1) if once else int(cursor) % len(q)
            with viewer.lock():
                d.time = i * dt
                d.qpos[:] = q[i]
                mj.mj_forward(m, d)
                viewer.user_scn.ngeom = 0
                decorate(viewer.user_scn, m, kind, q[i])
            viewer.sync()
            if once and cursor >= len(q):
                break
            time.sleep(0.008)
    for th in renderers:
        th.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?", choices=TASKS_VIEW, default="roundtrip")
    parser.add_argument(
        "--view",
        choices=[
            "close",
            "body",
            "wide",
            "left",
            "right",
            "wrist",
            "wrist-left",
            "wrist-right",
        ],
        default="close",
    )
    parser.add_argument("--once", action="store_true")
    parser.add_argument(
        "--single",
        action="store_true",
        help="Use the original 58-channel recording for pen, pen100, toss, walk, apple, ball or poker",
    )
    parser.add_argument(
        "--low",
        action="store_true",
        help="Use the new 30 mm bracket recordings for cups, wristrise, nailpick, edgepick or scanpick",
    )
    parser.add_argument("--speed", type=float, default=1.0)
    args = parser.parse_args()
    if not np.isfinite(args.speed) or args.speed <= 0:
        parser.error("Speed must be positive")
    if args.single and args.task not in (*TASKS[1:], "pen100"):
        parser.error("--single applies only to the original robot benchmarks")
    play(args.task, args.view, args.speed, args.once, low=args.low, single=args.single)
