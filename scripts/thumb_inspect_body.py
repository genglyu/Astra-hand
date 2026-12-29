"""Coupled 73-channel T800 and freely moving uniform pen. Pelvis supported."""

from functools import lru_cache
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from dual_trial import NATIVE_GAIN, velocity_limits
from hand import axis
from magic_drop_plan import SPREAD
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation
from t800_dual import AR, HEAD, LH, NATIVE, RH, validate
from t800_model import PALM, assemble
from t800_plan import Planner, smooth
from t800_trial import gains, transform
from thumb_probe import command
from thumb_spin import initial
from thumb_timing_data import SCALE, targets
from thumb_trials import trial


@lru_cache
def plant(visual=False):
    root = assemble("pen", visual)
    pen = root.find(".//body[@name='pen']")
    pen.remove(pen.find("geom[@name='insert']"))
    pen.find("geom[@name='barrel']").set("mass", ".014")
    m = validate(mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode")))
    m.opt.density = 1.2
    m.opt.viscosity = 1.8e-5
    return m


@lru_cache
def path(height=0.12, reach=0.0, neck=True, duration=800):
    m = plant()
    p = Planner(m, "pen")
    p.lo, p.hi = m.jnt_range[AR].T + np.array([[0.04], [-0.04]])
    base = p.fit(np.array([0.284, -0.361, 1.334]))
    orig, _rot = p.fk(base)
    steps = np.linspace(0, duration, 17)
    x = np.zeros((len(steps), 73))
    x[:, 13:20] = [-0.06, 0.14, 0.06, -0.27, 0.05, 0.02, -0.05]
    prev = base
    for i, phase in enumerate(smooth(steps / duration)):
        off = phase * np.array([0, reach, height])
        prev = p.fit(orig + off, prev) if i and (height or reach) else base
        pos, R = p.fk(prev)
        x[i, AR] = prev
        focus = pos + R @ initial()[22:25]
        x[i, HEAD] = (
            (1 - phase) * np.array([0.12, -0.32]) + phase * p.point(focus)
            if neck
            else [0.12, -0.32]
        )
    curve = CubicSpline(steps / 1000, x[:, NATIVE], bc_type="clamped")
    time = np.arange(duration + 1) / 1000
    return np.stack([curve(time, i) for i in range(3)])


def setup(m, plan, local):
    d = mj.MjData(m)
    d.qpos[NATIVE] = plan[0, 0]
    d.qpos[RH] = local[:22]
    d.qpos[LH] = SPREAD
    mj.mj_kinematics(m, d)
    h = d.body(PALM)
    d.qpos[73:] = transform(h.xpos, h.xmat.reshape(3, 3), local)[22:]
    mj.mj_forward(m, d)
    d.ctrl[22:44] = SPREAD + d.qfrc_bias[LH] / m.actuator_gainprm[22:44, 0]
    return d


class Body:
    def __init__(self, m, d):
        self.m, self.d = m, d
        self.kp, self.kd = (a[NATIVE_GAIN] for a in gains())
        self.a = np.zeros(m.nv)
        self.feed = self.a.copy()
        self.limit = m.actuator_ctrlrange[44:, 1]
        self.peak = 0.0
        self.energy = 0.0

    def step(self, goal, u):
        m, d = self.m, self.d
        self.a[NATIVE] = goal[2]
        mj.mj_mulM(m, d, self.feed, self.a)
        tau = (
            (goal[0] - d.qpos[NATIVE]) * self.kp
            + (goal[1] - d.qvel[NATIVE]) * self.kd
            + d.qfrc_bias[NATIVE]
            + self.feed[NATIVE]
        )
        self.peak = max(self.peak, np.max(abs(tau) / self.limit))
        d.ctrl[44:] = np.clip(tau, -self.limit, self.limit)
        d.ctrl[:22] = u
        mj.mj_step(m, d)
        self.energy += abs(d.qfrc_actuator[NATIVE] * d.qvel[NATIVE]).sum() * 0.001

    def relative(self):
        m, d = self.m, self.d
        mj.mj_kinematics(m, d)
        palm = d.body(PALM)
        R = Rotation.from_quat(palm.xquat, scalar_first=True).inv()
        return np.r_[
            d.qpos[RH],
            R.apply(d.qpos[73:76] - palm.xpos),
            (R * Rotation.from_quat(d.qpos[76:], scalar_first=True)).as_quat(
                scalar_first=True
            ),
        ]


@lru_cache
def caught():
    r, tr = trial(("refined", "still", 0, 1, -1), True, targets=command(5) / SCALE)
    assert r["passed"]
    return tr["q"][-1]


@lru_cache
def schedule(look, lift):
    # Same initial 100 ms. 500 ms neck turn, then 1100 ms for arm and tracking.
    turn = path(0, 0, look, 500)
    raise_arm = path(0.115 if lift else 0, 0.07 if lift else 0, look, 1100).copy()
    if look:
        t = np.linspace(0, 1, 1101)
        q0 = turn[0, -1, -2:]
        q1 = raise_arm[0, -1, -2:]
        for j, f in enumerate(
            [
                smooth(t),
                30 * t**2 * (1 - t) ** 2 / 1.1,
                60 * t * (1 - 3 * t + 2 * t * t) / 1.1**2,
            ]
        ):
            raise_arm[j, :, -2:] = (q0 if j == 0 else 0) + (q1 - q0) * f[:, None]
    np.testing.assert_allclose(turn[0, -1], raise_arm[0, 0], atol=1e-8)
    hold = np.zeros((3, 100, len(NATIVE)))
    hold[0] = turn[0, 0]
    return np.concatenate([hold, turn[:, :500], raise_arm], axis=1)


@lru_cache
def limits():
    return velocity_limits(plant())


def simulate(job):
    seed, held, look, lift = job
    m = plant()
    plan = schedule(look, lift)
    rng = np.random.default_rng(seed)
    local = caught().copy() if held else initial().copy()
    delta = rng.uniform(-17, 17) if held else rng.uniform(-0.10, 0.10)
    if held:
        local[22:25] += axis(local[25:]) * delta * 0.001
    else:
        local[23] += delta * 0.001
    m.opt.wind[:] = rng.uniform(-0.2, 0.2, 3)
    d = setup(m, plan, local)
    bot = Body(m, d)
    z = d.body(PALM).xpos[2]
    u = targets(112)[-1 if held else 0] / SCALE
    pen = m.geom("barrel").id
    thumb = m.body("right_thumb_DP").id
    finger = m.body("right_index_DP").id
    force = np.zeros(6)
    pad = np.zeros((1700, 2))
    peak = violation = 0.0
    records = []
    for i in range(1700):
        bot.step(plan[:, i], u)
        peak = max(peak, np.max(abs(d.qvel[:73]) / limits()))
        violation = max(
            violation,
            np.max(d.qpos[:73] - m.jnt_range[:73, 1]),
            np.max(m.jnt_range[:73, 0] - d.qpos[:73]),
        )
        for j, c in enumerate(d.contact):
            if c.efc_address < 0:
                continue
            ids = m.geom_bodyid[c.geom]
            mj.mj_contactForce(m, d, j, force)
            for k, b in enumerate((thumb, finger)):
                if b in ids:
                    pad[i, k] += force[0]
        if i + 1 in (100, 600, 1700):
            assert not d.warning.number.any()
            rel = bot.relative()
            shift = (rel[22:25] - caught()[22:25]) @ axis(caught()[25:]) * 1000
            drift = np.linalg.norm(rel[22:25] - local[22:25]) * 1000
            contacts = set()
            for c in d.contact:
                if c.efc_address >= 0 and pen in c.geom:
                    contacts.add(m.geom_bodyid[sum(c.geom) - pen])
            tactile = np.round(pad[i - 19 : i + 1] + rng.normal(0, 0.0015, (20, 2)), 3)
            records.append(
                (
                    {
                        "seed": seed,
                        "held": int(held),
                        "look": int(look),
                        "lift": int(lift),
                        "ms": i + 1,
                        "initial_mm": delta,
                        "shift_mm": shift,
                        "drift_mm": drift,
                        "rise_mm": (d.body(PALM).xpos[2] - z) * 1000,
                        "contact": int(thumb in contacts and finger in contacts),
                        "support": int(np.all(tactile.mean(0) > 0.02)),
                        "speed": peak,
                        "limit_rad": violation,
                        "torque": bot.peak,
                        "work_j": bot.energy,
                    },
                    d.qpos.copy(),
                )
            )
    return records


def collect(folder):
    import itertools
    from concurrent.futures import ProcessPoolExecutor

    from thumb_timing_data import write_csv

    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    states = []
    jobs = itertools.product(range(5300000, 5300096), (1, 0), (0, 1), (0, 1))
    with ProcessPoolExecutor(11) as pool:
        for i, records in enumerate(pool.map(simulate, jobs)):
            for row, q in records:
                rows.append(row)
                states.append(q)
            if i % 4 == 3:
                for k in (0, 3, 6):
                    np.testing.assert_array_equal(states[-12 + k], states[-3])
                for k in (0, 6):
                    np.testing.assert_array_equal(states[-11 + k], states[-8 + k])
            if i % 64 == 63:
                print(i + 1, flush=True)
    write_csv(folder / "body.csv", rows)
    np.save(folder / "body.npy", states)


if __name__ == "__main__":
    import sys
    from pathlib import Path

    collect(Path(sys.argv[1]))
