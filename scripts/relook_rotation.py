"""Learn when to request a second marker measurement during two-turn reorientation."""

import argparse
import ctypes
import json
import multiprocessing as mp
import subprocess
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import fruit
import mujoco as mj
import numpy as np
from apple_camera import TopCamera
from demo import profile
from effort import measured

OUT = Path(__file__).resolve().parents[1] / "outputs/relook"
LIB = OUT / "librotation.so"
MOTIONS = {
    "apple": ((0, 1.0), (0, 0.88), (0, 1.16), (1, 0.78), (1, 1.0), (2, 0.90), (3, 1.0)),
    "ball": ((0, 1.0), (0, "simple"), (0, "original"), (1, "original")),
}
SPLITS = {
    "pilot": (24, 7100000),
    "train": (160, 7110000),
    "cal": (64, 7120000),
    "test": (128, 7130000),
    "budget": (128, 7140000),
}
LEAD = 20
SETTLE = len(fruit.pre)
DURATION = 2 * fruit.PERIOD


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    root = Path(mj.__file__).parent
    src = Path(__file__).with_suffix(".cc")
    # An interrupted build must not replace a working simulator shared library.
    with TemporaryDirectory(dir=OUT) as tmp:
        path = Path(tmp) / LIB.name
        subprocess.run(
            [
                "g++",
                "-O2",
                "-ffp-contract=off",
                "-std=c++17",
                "-fPIC",
                "-shared",
                str(src),
                "-I",
                str(root / "include"),
                str(next(root.glob("libmujoco.so.*"))),
                "-o",
                str(path),
            ],
            check=True,
        )
        path.replace(LIB)


@lru_cache
def step():
    f = ctypes.CDLL(str(LIB)).rotate
    p = ctypes.c_void_p
    n = ctypes.c_int
    f.argtypes = [p, p, n, n, p, n, p, p]
    f.restype = n
    return f


@lru_cache
def template(kind):
    m = fruit.specimen(kind)
    names = ["hand", "thumb", "index", "middle", "ring", "pinky"]
    group = np.array(
        [
            names.index(m.body(j).name.split("_")[1])
            if m.body(j).name.startswith("right_")
            else -1
            for j in m.geom_bodyid
        ],
        dtype=np.int32,
    )
    args = fruit.motion_args(profile(kind + "_economy"))
    base = fruit.commands(kind, **args)
    pause = len(base) - 860 - DURATION if kind == "apple" else SETTLE + fruit.PERIOD
    strokes = []
    for extra, gain in MOTIONS[kind]:
        config = args | {"cycles": args["cycles"] + extra}
        z = fruit.commands(kind, **config)
        if isinstance(gain, str):
            other = fruit.commands(
                kind,
                **(
                    fruit.motion_args(profile(kind + "_simple"))
                    if gain == "simple"
                    else {"cycles": args["cycles"] + extra}
                ),
            )
            t = fruit.line(np.zeros(22), np.ones(22), 180)
            z[pause : pause + 180] += t * (
                other[pause : pause + 180] - z[pause : pause + 180]
            )
            z[pause + 180 :] = other[pause + 180 :]
        elif gain != 1:
            steady = fruit.commands(
                kind, **(config | {"coefficients": np.zeros_like(args["coefficients"])})
            )
            x = steady[pause:-860]
            z[pause:-860] = np.clip(
                x + gain * (z[pause:-860] - x), fruit.low, fruit.high
            )
        np.testing.assert_array_equal(z[:pause], base[:pause])
        strokes.append(z)
    assert pause - LEAD >= max(SETTLE, DURATION)
    return m, group, pause, strokes


def cases(kind, split):
    n, base = SPLITS[split]
    for i in range(n):
        for k, setting in enumerate(("nominal", "shift")):
            yield kind, base + 2 * i + k, setting


def start(kind, seed, setting):
    m = copy(template(kind)[0])
    rng = np.random.default_rng(seed)
    mass, mu = (
        rng.uniform([0.95, 0.74], [1.05, 0.82])
        if setting == "nominal"
        else rng.uniform([0.84, 0.50], [1.2, 0.94])
    )
    m.body("item").mass[:] *= mass
    m.body("item").inertia[:] *= mass
    skin = m.geom("skin").id
    m.geom_friction[skin, 0] = mu
    mj.mj_setConst(m, mj.MjData(m))
    yaw = rng.uniform(-np.pi, np.pi)
    for _ in range(128):
        delta = rng.uniform(-0.001, 0.001, 3)
        d = fruit.initial_pose(m, delta, [yaw, 0, 0])
        mj.mj_fwdPosition(m, d)
        if not any(skin in c.geom and c.dist < 0 for c in d.contact):
            return m, fruit.initial_pose(m, delta, [yaw, 0, 0]), delta, yaw
    raise RuntimeError("no valid start")


def camera(kind, m, seed):
    if kind == "ball":
        # Same two dots as the coloured ball mesh.
        normal = np.array([[0, 0.6, 0.8], [0, -0.8, 0.6]])
        return TopCamera(m, seed, marks=0.034 * normal, normals=normal)
    return TopCamera(m, seed)


def angle(obs):
    a = obs[1, :2] - obs[0, :2]
    if not obs[:, 2].all() or np.linalg.norm(a) < 40:
        return None
    return np.arctan2(a[1], a[0])


def optical(first, second):
    a, b = angle(first), angle(second)
    if a is None or b is None:
        return None
    return [np.sin(b - a), np.cos(b - a), np.sin(a), np.cos(a)]


def proprio(q, z, seed):
    # Encoder only. Residuals from the preceding 840 ms (including any initial hold),
    # aligned to the 20 ms capture lead. No prop state or simulated force.
    a = q[-DURATION:, :22]
    noisy = np.round(
        a + np.random.default_rng([seed, 726]).normal(0, 0.0001, a.shape), 4
    )
    e = (noisy - z[-DURATION:]) * 1000
    periods = e.reshape(2, fruit.PERIOD, 22)
    digits = [0, 1, 2, 4, 9, 10, 11, 13, 14, 15, 18, 19, 20]
    return np.r_[
        e[:, digits].mean(0),
        e[:, digits].std(0),
        np.abs(periods[1] - periods[0])[:, digits].mean(0),
        e[-40:, digits].mean(0),
    ]


def evaluate(case, model=None, check=False):
    kind, seed, setting = case
    m, d, delta, yaw = start(*case)
    _, group, pause, strokes = template(kind)
    z = strokes[0]
    results = np.empty((max(map(len, strokes)), 93))
    q0 = d.qpos.copy()

    def play(data, u, start, stop):
        if (
            u.shape != (len(u), 22)
            or u.dtype != np.float64
            or not u.flags.c_contiguous
            or stop > len(u)
            or len(u) > len(results)
        ):
            raise ValueError("control array")
        code = step()(
            m._address,
            data._address,
            start,
            stop,
            u.ctypes.data,
            m.geom("skin").id,
            group.ctypes.data,
            results.ctypes.data,
        )
        if code:
            raise RuntimeError((case, code))

    take_first = model is None or model["threshold"] < 2.0
    eye = camera(kind, m, seed + 21800) if take_first else None
    play(d, z, 0, SETTLE)
    first = eye.capture(d.qpos) if take_first else None
    play(d, z, SETTLE, pause - LEAD)
    x = proprio(results[: pause - LEAD, :22], z[: pause - LEAD], seed)
    if model is not None:
        from relook_policy import act, ask

        look = take_first and angle(first) is not None and ask(model, x)
    else:
        look = True
    second = eye.capture(d.qpos) if look else None
    play(d, z, pause - LEAD, pause)
    image = optical(first, second) if look else None
    if model is None:
        choices = range(1 if check else len(strokes))
    else:
        choices = [act(model, x, image)]
    out = {}
    for j in choices:
        u = strokes[j]
        play(copy(d), u, pause, len(u))
        h = results[: len(u)]
        if not np.isfinite(h).all():
            raise RuntimeError(case)
        q = np.vstack((q0, h[:, :29]))
        r, tr = fruit.assess(
            kind,
            m,
            u,
            q,
            h[:, 29:57],
            h[:, 57:79],
            h[:, 79:85].astype(np.int32),
            h[:, 85:91],
            h[:, 91],
            h[:, 92],
        )
        if check and j == 0:
            ref, original = fruit.play(
                kind,
                m=m,
                rotation=[yaw, 0, 0],
                delta=delta,
                **fruit.motion_args(profile(kind + "_economy")),
            )
            np.testing.assert_array_equal(q, original["qpos"])
            for name in (
                "normal_n",
                "penetration_m",
                "self_penetration_m",
                "torque_nm",
                "qvel",
            ):
                np.testing.assert_array_equal(tr[name], original[name])
            assert r["passed"] == ref["passed"]
        out[str(j)] = {
            k: r[k]
            for k in (
                "passed",
                "retained",
                "turns",
                "max_joint_speed_ratio",
                "command_limit_violations",
                "max_penetration_mm",
                "max_self_penetration_mm",
                "peak_tilt_deg",
                "final_yaw_span_deg_500ms",
            )
        }
        out[str(j)]["ms"] = len(u)
        out[str(j)]["work"] = measured(tr)["positive_work_j"]
    return {
        "seed": seed,
        "setting": setting,
        "local": x.tolist(),
        "first": (angle(first) is not None if take_first else None),
        "look": bool(look),
        "image": image,
        "branches": out,
    }


def run(job):
    return evaluate(*job)


def collect(folder, kinds, splits, jobs, live):
    folder.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as pool:
        for split in splits:
            for kind in kinds:
                model = (
                    json.loads((folder / f"{kind}_policy.json").read_text())
                    if live
                    else None
                )
                tag = "live" if live else split
                path = folder / f"{kind}_{tag}.jsonl"
                items = list(cases(kind, split))
                done = 0
                if path.exists():
                    with path.open() as f:
                        for i, line in enumerate(f):
                            assert json.loads(line)["seed"] == items[i][1]
                            done += 1
                with path.open("a") as f:
                    for row in pool.map(run, [(c, model) for c in items[done:]]):
                        print(
                            json.dumps(row, separators=(",", ":"), allow_nan=False),
                            file=f,
                            flush=True,
                        )
                print(kind, split, len(items), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("split", nargs="+")
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--live", action="store_true")
    args = p.parse_args()
    if args.live and args.split != ["test"]:
        p.error("live replay expects the test split")
    build()
    collect(args.folder, ("apple", "ball"), args.split, args.jobs, args.live)
