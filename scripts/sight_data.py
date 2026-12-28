"""Independent trials. Only the renderer and evaluation/training labels see the MuJoCo state."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import argparse
from copy import copy
from pathlib import Path
from time import monotonic

import mujoco as mj
import numpy as np
from edge import LIMIT
from hand import ROOT
from optics import RIG, Renderer, measure
from scipy.spatial.transform import Rotation
from weighted import OUTPUT

CACHE = ROOT / ".cache" / "sight"
SEEDS = {"fit": 34371, "val": 44377, "test": 54371}
LENGTH = 1700
INTERVAL = 10
TICKS = np.arange(0, LENGTH + 1, INTERVAL)
LABELS = ("index", "middle")


def episode(rig, split, number, *, shock=False):
    rng = np.random.default_rng([SEEDS[split], number])
    m = copy(rig.m)
    mu = rng.uniform(0.65, 0.75)
    grams = rng.uniform(13.0, 15.0)
    m.body("pen").inertia[:] *= grams / 14
    m.body("pen").mass[:] = grams * 0.001
    m.geom("barrel").friction[0] = mu
    with np.load(OUTPUT / "weighted.npz") as src:
        u = src["ctrl"]
        initial = src["qpos"][0]
        m.opt.gravity[:] = src["gravity"]
    mj.mj_setConst(m, mj.MjData(m))
    # All episodes use the same logged open-loop skill. Perturb the actual initial pose,
    # marker roll, friction and mass. No episode is dropped on the basis of its outcome.
    delta = rng.uniform(-1.0, 1.0, 5) * LIMIT
    roll = rng.uniform(-np.pi, np.pi)
    d = mj.MjData(m)
    d.qpos[:] = initial
    d.qpos[22:25] += delta[:3]
    rot = (
        Rotation.from_rotvec([0.0, *delta[3:]])
        * Rotation.from_quat(d.qpos[25:], scalar_first=True)
        * Rotation.from_euler("z", roll)
    )
    d.qpos[25:] = rot.as_quat(scalar_first=True)
    gids = m.geom("barrel").id
    digits = {
        i: j
        for i, body in enumerate(m.geom_bodyid)
        for j, label in enumerate(LABELS)
        if m.body(body).name.startswith("right_" + label + "_")
    }
    q = np.zeros((len(u) + 1, m.nq))
    v = np.zeros((len(u) + 1, 6))
    normal = np.zeros((len(u) + 1, 2))
    q[0] = d.qpos
    impulse_ms = int(rng.choice([580, 700, 820, 940]))
    direction = rng.normal(size=3)
    force = direction / np.linalg.norm(direction) * 0.4
    twist = rng.choice([-1, 1]) * 0.002
    body = m.body("pen").id
    for i, cmd in enumerate(u, 1):
        d.ctrl[:] = cmd
        if shock and impulse_ms < i <= impulse_ms + 6:
            # A 6 ms external disturbance, exclusively in stress tests.
            pen_axis = Rotation.from_quat(d.qpos[25:], scalar_first=True).as_matrix()[
                :, 2
            ]
            d.xfrc_applied[body, :3] = force
            d.xfrc_applied[body, 3:] = twist * pen_axis
        elif shock and i == impulse_ms + 7:
            d.xfrc_applied[body] = 0
        mj.mj_step(m, d)
        q[i] = d.qpos
        v[i] = d.qvel[22:]
        for c in d.contact:
            if c.efc_address < 0 or gids not in c.geom:
                continue
            other = c.geom1 if c.geom2 == gids else c.geom2
            if other in digits:
                normal[i, digits[other]] += max(0.0, d.efc_force[c.efc_address])
    if not np.isfinite(q).all() or any(w.number for w in d.warning):
        raise ValueError("Invalid physics")
    return {
        "qpos": q,
        "velocity": v,
        "force": normal,
        "initial_delta": delta,
        "material": [grams, mu, roll],
        "impulse_ms": impulse_ms if shock else -1,
    }


def record(rig, split, i, dest, challenge=None):
    episode_data = episode(rig, split, i, shock=challenge == "push")
    rng = np.random.default_rng([SEEDS[split] + 74232, i])
    shifts = np.zeros((len(RIG), 3))
    if challenge == "shift":
        angle = rng.uniform(0, 2 * np.pi, len(RIG))
        shifts = (
            np.stack(
                [
                    np.array([np.cos(a), np.sin(a), 0.0]) @ cam.basis
                    for a, cam in zip(angle, RIG)
                ]
            )
            * 0.001
        )
    q = episode_data["qpos"]
    marks = np.zeros((len(TICKS), len(RIG), 6, 7), np.float32)
    masks = np.zeros((len(TICKS), len(RIG), 15, 20), np.float16)
    for n, t in enumerate(TICKS):
        for camera in range(len(RIG)):
            image, z = rig.image(q[t], camera, depth=camera == 2, shift=shifts[camera])
            if challenge == "blur":
                # Approximate an 8 ms exposure with five subframes ending at t.
                frames = [
                    rig.image(q[max(0, t - lag)], camera)[0] for lag in (2, 4, 6, 8)
                ]
                image = np.rint(np.mean([image, *frames], axis=0)).astype(np.uint8)
            marks[n, camera], masks[n, camera] = measure(image, z)
    tmp = dest.with_suffix(".part.npz")
    np.savez_compressed(
        tmp, **episode_data, ticks=TICKS, marks=marks, masks=masks, shifts=shifts
    )
    tmp.replace(dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", type=int, default=192)
    ap.add_argument("--val", type=int, default=32)
    ap.add_argument("--test", type=int, default=64)
    ap.add_argument("--out", type=Path, default=CACHE)
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--challenge", choices=("push", "shift", "blur"))
    opt = ap.parse_args()
    if opt.challenge:
        opt.out = opt.out / opt.challenge
        opt.fit = 0
    rig = Renderer()
    began = monotonic()
    try:
        count = 0
        for i in range(max(opt.fit, opt.val, opt.test)):
            for split in SEEDS:
                if i >= getattr(opt, split):
                    continue
                folder = opt.out / split
                folder.mkdir(exist_ok=True, parents=True)
                dest = folder / f"{i:04d}.npz"
                if opt.reuse and dest.exists():
                    continue
                record(rig, split, i, dest, opt.challenge)
                count += 1
                if count <= 5 or count % 8 == 0:
                    print(
                        split,
                        i,
                        "total",
                        count,
                        "s",
                        round(monotonic() - began, 2),
                        flush=True,
                    )
    finally:
        rig.close()
    print("Saved", count, "episodes", flush=True)


if __name__ == "__main__":
    main()
