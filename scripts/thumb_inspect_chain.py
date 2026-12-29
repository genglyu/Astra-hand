"""One continuous spin, catch, head turn and possible arm raise. No object reset."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from thumb_inspect_body import PALM, RH, Body, initial, limits, plant, schedule, setup
from thumb_inspect_data import action
from thumb_timing_data import write_csv
from thumb_trials import conditions, score


def simulate(job, trace=None, online=None, *, preparation=None):
    group, seed, lift = job
    m = plant()
    plan = schedule(True, lift)
    wait = plan[:, 600].copy()
    wait[1:] = 0
    local = initial().copy()
    flow, delta, angles, mass, mu = conditions(seed, group)
    if mass:
        from copy import copy

        m = copy(m)
        pen = m.body("pen").id
        m.body_mass[pen] *= 1 + mass
        m.body_inertia[pen] *= 1 + mass
        m.geom("barrel").friction[0] += mu
        mj.mj_setConst(m, mj.MjData(m))
    local[22:25] += delta * 0.001
    local[25:] = (
        Rotation.from_euler("zy", angles, degrees=True)
        * Rotation.from_quat(local[25:], scalar_first=True)
    ).as_quat(scalar_first=True)
    if preparation is not None:
        # The head has already turned before the pen comes to rest on the thumb.
        plan = np.repeat(wait[:, None, :], plan.shape[1], axis=1)
    d = setup(m, plan, local)
    bot = Body(m, d)
    u = action(0, 1) if preparation is None else preparation.commands
    n = len(u)
    q = np.zeros((n + 1, 29))
    v = np.zeros((n, 22))
    pivot = np.zeros((n + 1, 3))
    load = np.zeros((n, 3))
    pen = m.geom("barrel").id
    thumb = m.body("right_thumb_DP").id
    finger = m.body("right_index_DP").id
    wrench = np.zeros(6)
    depth = peak = over = 0.0
    pad = np.zeros((n + 1710, 2))
    states = []
    rng = np.random.default_rng([8271, seed])
    row = {}
    samples = {}
    for i in range(n + (1710 if preparation is None else 0)):
        if preparation is not None and i <= 110:
            preparation.read(i, d.qpos, pad)
        if i <= n:
            q[i] = bot.relative()
            mj.mj_comPos(m, d)
            palm = d.body(PALM)
            pivot[i] = palm.xmat.reshape(3, 3).T @ (d.xipos[thumb] - palm.xpos)
        m.opt.wind[:] = flow[int(i >= 220)]
        tick = max(i - n, 0)
        # Dwell at the first viewpoint while the 10 ms exposure result arrives.
        step = tick if tick < 600 else max(600, tick - 10)
        if trace is not None and i % 10 == 0:
            trace.append(d.qpos.copy())
        bot.step(wait if 600 <= tick < 610 else plan[:, step], u[min(i, n - 1)])
        peak = max(peak, np.max(abs(d.qvel[:73]) / limits()))
        over = max(
            over,
            np.max(d.qpos[:73] - m.jnt_range[:73, 1]),
            np.max(m.jnt_range[:73, 0] - d.qpos[:73]),
        )
        if preparation is not None and d.warning.number.any():
            if i <= 110:
                raise RuntimeError("Invalid preparation prefix")
            stats = preparation.audit(q, pivot, v, load, peak, over, bot.peak)
            return {
                **stats,
                "warning_ms": i + 1,
                "passed": 0,
                "safe": 0,
                "turn": 0,
                "solo": 0,
                "stable": 0,
            }, states
        if i < n:
            v[i] = d.qvel[RH]
        for j, c in enumerate(d.contact):
            depth = min(depth, c.dist)
            if c.efc_address < 0:
                continue
            ids = m.geom_bodyid[c.geom]
            mj.mj_contactForce(m, d, j, wrench)
            if i < n and pen in c.geom:
                b = m.body(m.geom_bodyid[sum(c.geom) - pen]).name
                k = 0 if "thumb" in b else 1 if "index" in b or "middle" in b else 2
                load[i, k] += wrench[0]
            if i >= n or (preparation is not None and i < 110):
                for k, body in enumerate((thumb, finger)):
                    if body in ids:
                        pad[i, k] += wrench[0]
        if i == n - 1:
            spin_depth = depth
        t = i + 1 - n
        if t in (100, 600, 610, 1710):
            assert not d.warning.number.any()
            contacts = {
                m.geom_bodyid[sum(c.geom) - pen]
                for c in d.contact
                if c.efc_address >= 0 and pen in c.geom
            }
            rel = bot.relative()
            tactile = np.round(pad[i - 19 : i + 1] + rng.normal(0, 0.0015, (20, 2)), 3)
            row.update(
                {
                    f"pad{t}": int(np.all(tactile.mean(0) > 0.02)),
                    f"pinch{t}": int(thumb in contacts and finger in contacts),
                    f"drift{t}": np.linalg.norm(rel[22:25] - q[n, 22:25]) * 1000,
                    f"speed{t}": peak,
                    f"range{t}": over,
                    f"torque{t}": bot.peak,
                    f"depth{t}": -depth * 1000,
                }
            )
            if t in (600, 1710):
                states.append(d.qpos.copy())
            if online is not None:
                # No score or object pose is passed to the decision rule.
                samples[t] = row[f"pad{t}"]
                if t in (600, 1710):
                    online.expose(d.qpos.copy(), t)
                if t != 600 and online.done(samples, t):
                    break
    if preparation is not None:
        assert not d.warning.number.any()
        q[n] = bot.relative()
        mj.mj_comPos(m, d)
        palm = d.body(PALM)
        pivot[n] = palm.xmat.reshape(3, 3).T @ (d.xipos[thumb] - palm.xpos)
        row = preparation.audit(q, pivot, v, load, peak, over, bot.peak)
    result = score(
        ("T800", group, seed, 1, -1),
        False,
        q,
        v,
        pivot,
        load,
        spin_depth,
        u,
        [m.joint(i).name for i in RH],
    )
    return {**result, "lift": lift, **row}, states


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    jobs = [
        (g, 5400001 + i, a) for i in range(64) for g in ("draft", "mix") for a in (0, 1)
    ]
    with ProcessPoolExecutor(10) as pool:
        rows, states = zip(*pool.map(simulate, jobs))
    for i in range(0, len(rows), 2):
        np.testing.assert_array_equal(states[i][0], states[i + 1][0])
        assert all(
            rows[i][k] == rows[i + 1][k]
            for k in rows[i]
            if k != "lift" and not k.endswith("1710")
        )
    write_csv(folder / "chain.csv", rows)
    np.save(folder / "chain.npy", states)
