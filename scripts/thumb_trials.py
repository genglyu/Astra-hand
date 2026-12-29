"""Score thumb-tip rotation with contact provenance, time-step checks and paired gusts."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from functools import lru_cache
from pathlib import Path

import demo
import hand
import mujoco as mj
import numpy as np
import spin
import thumb_spin as task
from scipy.spatial.transform import Rotation


@lru_cache(maxsize=1)
def template():
    return task.plant()


def conditions(seed, group):
    rng = np.random.default_rng(seed)
    flow = rng.uniform(-1, 1, (2, 3)) * [1, 1, 0.5]
    pos = rng.uniform(-1, 1, 3) * 0.10
    angles = rng.uniform(-1, 1, 2) * 0.08
    mass, mu = rng.uniform(-1, 1, 2) * [0.01, 0.01]
    if isinstance(group, int):
        # Factorial ablations keep all random draws paired with the original mix.
        return (
            flow * (0.20 if group & 1 else 0),
            pos
            * bool(group & 2)
            * np.array([not (group & (16 << axis)) for axis in range(3)]),
            angles * bool(group & 4),
            mass if group & 8 else 0,
            mu if group & 8 else 0,
        )
    if group not in ("pose", "mix", "position"):
        pos[:] = 0
    if group not in ("pose", "mix", "angle"):
        angles[:] = 0
    if group not in ("material", "mix"):
        mass = mu = 0
    return (
        flow * {"light": 0.03, "draft": 0.20, "mix": 0.20}.get(group, 0.0),
        pos,
        angles,
        mass,
        mu,
    )


def degrees_xy(v):
    raw = np.unwrap(np.arctan2(-v[..., 1], v[..., 0]), axis=0)
    return np.degrees(raw - raw[0])


def reset(m, group, seed, sub):
    m.opt.timestep = 0.001 / sub
    if group == "vacuum":
        m.opt.density = m.opt.viscosity = 0
    flow, delta, angles, mass, mu = conditions(seed, group)
    d = mj.MjData(m)
    pen = m.geom("barrel").id
    if mass:
        m.body_mass[-1] *= 1 + mass
        m.body_inertia[-1] *= 1 + mass
        m.geom_friction[pen, 0] += mu
        mj.mj_setConst(m, d)
    mj.mj_resetData(m, d)
    d.qpos[:] = task.initial()
    d.qpos[22:25] += delta * 0.001
    if angles.any():
        d.qpos[25:] = (
            Rotation.from_euler("zy", angles, degrees=True)
            * Rotation.from_quat(d.qpos[25:], scalar_first=True)
        ).as_quat(scalar_first=True)
    return d, flow


def trial(
    spec,
    keep=False,
    *,
    grip=None,
    camera=None,
    targets=None,
    driver=None,
    servo=None,
    coast_delay_ms=0,
    prefix_ms=0,
    sides=None,
    finished=None,
):
    key, group, seed, sub, cut = spec
    m = copy(template())
    d, flow = reset(m, group, seed, sub)
    pen = m.geom("barrel").id
    thumb = m.body("right_thumb_DP").id
    u = task.commands(key, grip=grip)
    if driver is not None and camera is not None:
        raise ValueError("select one source of commands")
    if prefix_ms < 0 or (prefix_ms and (targets is None or coast_delay_ms)):
        raise ValueError("extra preparation requires a matching trajectory")
    if targets is not None:
        if (
            camera is not None
            or driver is not None
            or targets.shape != (len(u) + prefix_ms, 22)
        ):
            raise ValueError("targets require a fixed complete trajectory")
        u = targets
    if finished is not None and (targets is None or servo is None or not prefix_ms):
        raise ValueError("dynamic preparation needs a bounded target buffer and servo")
    n = len(u) * sub
    if sides is not None:
        if sides.shape != (n, 2):
            raise ValueError("need both opposing forces per physics step")
        sides.fill(0)
    q = np.empty((n + 1, 29))
    q[0] = d.qpos
    v = np.empty((n, 28))
    pivot = np.empty((n + 1, 3))
    load = np.zeros((n, 3))
    wrench = np.empty(6)
    depth = 0.0
    for i in range(n):
        if finished is not None and i % sub == 0 and finished(i // sub):
            # A variable preparation duration must not reveal the eventual
            # launch timing to the policy. The buffer is only an upper bound.
            if i < 1150 * sub:
                raise ValueError("finished before the minimum trial duration")
            prefix_ms = i // sub - 1150
            q, pivot, v, load, u = (
                q[: i + 1],
                pivot[: i + 1],
                v[:i],
                load[:i],
                u[: i // sub],
            )
            break
        if camera is not None and i == 350 * sub:
            # One exposure, followed by 10 ms of unchanged controls.
            updated = task.commands(key, grip=camera(d.qpos.copy()))
            np.testing.assert_array_equal(updated[:360], u[:360])
            u[360:] = updated[360:]
        # Counterfactual only. Free-joint angular velocities use local body axes.
        if i == cut * sub:
            d.qvel[25:27] = 0
        m.opt.wind[:] = flow[int(i >= 220 * sub)]
        if servo is not None and i % sub == 0:
            servo(i // sub, m, d)
        if driver is not None and i % sub == 0:
            u[i // sub] = driver(i // sub, d.qpos.copy())
        d.ctrl[:] = u[i // sub]
        mj.mj_step(m, d)
        if d.warning.number.any() or not np.isfinite(d.qpos).all():
            raise RuntimeError((spec, i))
        pivot[i] = d.xipos[thumb]
        q[i + 1] = d.qpos
        v[i] = d.qvel
        depth = min(depth, d.sensordata[0])
        for j, c in enumerate(d.contact):
            if pen not in c.geom or c.efc_address < 0:
                continue
            body = m.body(m.geom_bodyid[sum(c.geom) - pen]).name
            mj.mj_contactForce(m, d, j, wrench)
            if sides is not None and ("index" in body or "middle" in body):
                sides[i, int("middle" in body)] += wrench[0]
            load[
                i,
                0
                if "thumb" in body
                else 1
                if "index" in body or "middle" in body
                else 2,
            ] += wrench[0]
    mj.mj_kinematics(m, d)
    mj.mj_comPos(m, d)
    pivot[-1] = d.xipos[thumb]
    return score(
        spec,
        keep,
        q,
        v,
        pivot,
        load,
        depth,
        u,
        [m.joint(i).name for i in range(22)],
        coast_delay_ms=coast_delay_ms,
        prefix_ms=prefix_ms,
    )


def score(
    spec, keep, q, v, pivot, load, depth, u, names, *, coast_delay_ms=0, prefix_ms=0
):
    """Independent scoring in palm coordinates, also used on the moving body."""
    key, group, seed, sub, cut = spec
    n = len(v)
    axis = hand.axis(q[:, 25:])
    center = q[:, 22:25]
    ends = center[:, None, :] + axis[:, None, :] * np.array([-0.071, 0.071])[:, None]
    radii = ends - pivot[:, None, :]
    endpoint = degrees_xy(radii)
    rotation = degrees_xy(axis)
    if not 0 <= coast_delay_ms <= 100:
        raise ValueError("invalid coast delay")
    if prefix_ms and len(u) != 1150 + prefix_ms:
        raise ValueError("preparation length mismatch")
    coast_delay_ms += prefix_ms
    coast = slice((180 + coast_delay_ms) * sub, (400 + coast_delay_ms) * sub)
    tail = slice(-500 * sub, None)
    share = (load[coast, 0] > 0.005).mean()
    other = load[coast, 1:].sum(1).max()
    coast_deg = rotation[coast.stop] - rotation[coast.start]
    held = ((load[tail, 0] > 0.005) & (load[tail, 1] > 0.005)).mean()
    drift = 1000 * np.linalg.norm(np.ptp(center[-500 * sub - 1 :], axis=0))
    wobble = np.linalg.norm(np.ptp(axis[-500 * sub - 1 :], axis=0))
    escaped = np.flatnonzero(np.linalg.norm(center - pivot, axis=1) > 0.12)
    end = int(escaped[0]) if len(escaped) else n
    radial = np.linalg.norm(radii[: end + 1, :, :2], axis=2).min() * 1000
    offset = np.linalg.norm((center - pivot)[coast, :2], axis=1).max() * 1000
    speed = (np.abs(v[:, :22]) / spin.SPEED).max()
    bounds = demo.check_commands(names, u, q[::sub])
    safe = speed <= 1 and depth > -0.002 and not bounds
    turn = (
        not len(escaped)
        and abs(rotation[end] - 360) < 18
        and np.max(abs(endpoint[end] - 360)) < 20
        and radial > 30
    )
    solo = coast_deg > 210 and share > 0.25 and other < 0.005 and offset < 20
    stable = held > 0.95 and drift < 4 and wobble < 0.12
    row = {
        "policy": key,
        "group": group,
        "seed": seed,
        "substeps": sub,
        "cut_ms": cut,
        "passed": int(safe and turn and solo and stable),
        "safe": int(safe),
        "turn": int(turn),
        "solo": int(solo),
        "stable": int(stable),
        "loss_ms": end / sub if len(escaped) else None,
        "degrees": rotation[end],
        "end_a": endpoint[end, 0],
        "end_b": endpoint[end, 1],
        "radius_mm": radial,
        "coast_deg": coast_deg,
        "thumb_share": share,
        "other_peak_n": other,
        "offset_mm": offset,
        "caught_share": held,
        "drift_mm": drift,
        "axis_span": wobble,
        "speed_ratio": speed,
        "depth_mm": -1000 * depth,
        "bounds": bounds,
    }
    row = {
        k: round(float(x), 6) if isinstance(x, np.floating) else x
        for k, x in row.items()
    }
    if keep:
        return row, {
            "q": q,
            "v": v,
            "load": load,
            "pivot": pivot,
            "rotation": rotation,
            "endpoint": endpoint,
            "ctrl": u,
        }
    return row


def suite(count, base, keys):
    for key in keys:
        for sub in (1, 2, 4):
            yield key, "still", 0, sub, -1
        for seed in range(base, base + count):
            for group in ("light", "draft", "pose", "material", "mix"):
                yield key, group, seed, 1, -1
    if keys[-1] == "refined":
        for seed in range(base, base + count):
            for group in ("position", "angle"):
                yield "refined", group, seed, 1, -1
            for sub in (2, 4):
                yield "refined", "light", seed, sub, -1
    yield keys[-1], "vacuum", 0, 1, -1
    for sub in (1, 2, 4):
        for cut in (190, 260, 330):
            yield keys[-1], "still", 0, sub, cut


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", type=int, default=12)
    p.add_argument("--count", type=int, default=96)
    p.add_argument(
        "--baseline", action="store_true", help="Repeat the earlier comparison"
    )
    args = p.parse_args()
    keys = ("first", "selected") if args.baseline else ("first", "selected", "refined")
    base = 513700 if args.baseline else 621500
    args.out.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(trial, suite(args.count, base, keys)))
    with (args.out / "trials.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for key, group, sub in sorted(
        {(r["policy"], r["group"], r["substeps"]) for r in rows}
    ):
        a = [
            r
            for r in rows
            if r["policy"] == key
            and r["group"] == group
            and r["substeps"] == sub
            and r["cut_ms"] == -1
        ]
        print(
            key,
            group,
            sub,
            len(a),
            {
                k: sum(r[k] for r in a)
                for k in ("passed", "turn", "solo", "stable", "safe")
            },
        )


if __name__ == "__main__":
    main()
