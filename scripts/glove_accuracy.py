"""Precision tracking and oscillation tests, free-hand and with rated torques.

The control process receives encoder samples, a timestamped reference and
local calibration. Test-only logs read the plant after motor commands.
"""

from dataclasses import asdict, dataclass, replace
from functools import lru_cache

import mujoco as mj
import numpy as np
from demo import check_commands
from glove_bow import BASE
from glove_preload import ASSISTED, preload
from glove_rig import Trial, bias, lookup, scene
from glove_servo import BEND, CORE, SIDES, Gains, Local
from glove_study import rne
from spin import HIGH, LOW, SPEED

ROOT = BASE / "control"
STEP = 2
DEFAULT_GAINS = Gains()
LIGHT = "thumb_base"


def pose(deep=False, preloaded=False):
    opened = np.array(
        [
            44.0,
            -8.0,
            4.0,
            -3.0,
            12.0,
            9.0,
            -2.0,
            13.0,
            7.0,
            7.0,
            -2.0,
            12.0,
            8.0,
            8.0,
            3.0,
            12.0,
            8.0,
            4.0,
            10.0,
            6.0,
            12.0,
            8.0,
        ]
    )
    folded = np.array(
        [
            52.0,
            -14.0,
            36.0,
            -5.0,
            54.0,
            31.0,
            -3.0,
            38.0,
            24.0,
            58.0,
            -4.0,
            70.0,
            40.0,
            60.0,
            4.0,
            72.0,
            42.0,
            7.0,
            62.0,
            8.0,
            72.0,
            42.0,
        ]
    )
    if preloaded:
        opened[[4, 11, 15, 20]] = 20.0
        opened[[12, 16, 21]] = 13.0
    if deep:
        opened[[4, 11, 15, 20]] = 0.5
    return np.deg2rad(opened), np.deg2rad(folded)


@dataclass(frozen=True)
class Case:
    seed: int = 13579246
    loaded: bool = True
    scale: float = 1.0
    scatter: float = 0.0
    friction: float = 1.0
    damping: float = 0.0
    drag: float = 0.0
    torque: float = 1.0
    kd: float = 1.0
    mass_error: float = 0.0
    encoder_ms: int = 2
    transmit_ms: int = 2
    estimate_ms: int = 2
    noise_deg: float = 0.015
    bias_deg: float = 0.01
    quantum_deg: float = 0.02
    duration: int = 780
    dwell: int = 1300
    cycles: int = 1
    wrist: float = 0.0
    end: str = "work"
    bare: bool = False
    jitter: float = 0.0


def setting(case, nominal=False):
    return Trial(
        shape="short",
        design="stock" if case.bare else "free",
        angle=0.0 if nominal else case.wrist,
        fric=1.0 if nominal else case.friction,
        scale=1.0 if nominal else case.scale,
        drag=0.0 if nominal else case.drag,
        damp=0.0 if nominal else case.damping,
        system=LIGHT,
    )


def calibration(bare=False, loaded=True):
    c = setting(Case(bare=bare), True)
    m = scene(c, empty=True)
    loss = m.dof_solimp[:, 0]
    resistance = (
        2
        * loss
        / ((1.0 - loss) * m.dof_solref[:, 0] * m.dof_solimp[:, 1] * m.dof_invweight0)
    )
    time_scale = (resistance - m.actuator_biasprm[:, 2]) / m.actuator_gainprm[:, 0]
    return {
        "time_scale": time_scale,
        "kp": m.actuator_gainprm[:, 0].copy(),
        "kd": -m.actuator_biasprm[:, 2].copy(),
        "friction": m.dof_frictionloss.copy(),
        "lower": LOW,
        "upper": HIGH,
        "limit": m.actuator_forcerange[:, 1].copy(),
        "law": None if bare else (preload() if loaded else lookup("free", LIGHT)),
        "viscous": float(loaded),
    }


def minimum_jerk(t, millis):
    f = np.clip(t / millis, 0.0, 1.0)
    a = 1.0e3 / millis
    return (
        f * f * f * (10.0 + f * (6.0 * f - 15.0)),
        30.0 * f * f * (1.0 - f) ** 2 * a,
        60.0 * f * (1.0 - f) * (1.0 - 2.0 * f) * a * a,
    )


def program(c):
    p, r = pose(c.end == "edge", c.loaded)
    if c.jitter:
        rng = np.random.default_rng(c.seed + 351)
        p += np.deg2rad(rng.uniform(-1.0, 1.0, 22) * c.jitter)
        r += np.deg2rad(rng.uniform(-1.0, 1.0, 22) * c.jitter)
    if c.end == "micro":
        r = p.copy()
        p = p.copy()
        r[BEND] += np.deg2rad(1.0)
        r[SIDES] -= np.deg2rad(0.8)
    if c.end == "hold":
        r = p.copy()
    times = []
    rest = 900
    start = rest
    for _ in range(c.cycles):
        for key in ("extend", "curl"):
            times.append(
                {
                    "name": key,
                    "start": start,
                    "end": start + c.duration,
                    "stop": start + c.duration + c.dwell,
                }
            )
            start += c.duration + c.dwell
    q = np.tile(r, (start + 1, 1))
    v = np.zeros_like(q)
    a = np.zeros_like(q)
    for item in times:
        i, j = item["start"], item["stop"]
        begin, last = (r, p) if item["name"] == "extend" else (p, r)
        pos, vel, acc = minimum_jerk(np.arange(j - i)[:, None], c.duration)
        q[i:j] = begin + pos * (last - begin)
        v[i:j] = vel * (last - begin)
        a[i:j] = acc * (last - begin)
    return q, v, a, times


@lru_cache(maxsize=4)
def reference_model(bare, split_palm=False):
    m = scene(setting(Case(bare=bare), True), empty=True, split_palm=split_palm)
    return m, mj.MjData(m)


def precompute(c, ctl, q, v, a, *, split_palm=False):
    # Only desired states enter RNE. Include rotor inertia explicitly, as
    # mj_rne omits it. Never use the simulated contact forces or actual qacc.
    m, d = reference_model(c.bare, True) if split_palm else reference_model(c.bare)
    if ctl.glove:
        ctl.glove.reset_memory()
    lead = np.empty_like(q)
    torque = np.zeros(22)
    for i in np.unique(
        (np.arange(0, len(q) - 1, STEP) + c.estimate_ms + STEP // 2).clip(
            max=len(q) - 1
        )
    ):
        rne(m, d, q[i], v[i], a[i], torque)
        dynamic = torque + m.dof_armature * a[i] + m.dof_damping * v[i]
        lead[i] = ctl.reference(q[i], v[i], dynamic)
    return lead


def vary(m, c, *, law=None):
    if c.mass_error:
        # Perturb the model inertia and mass together, never the COM or BVH.
        m.body_mass[1:] *= 1.0 + c.mass_error
        m.body_inertia[1:] *= 1.0 + c.mass_error
        mj.mj_setConst(m, mj.MjData(m))
    m.actuator_gainprm[:, 0] *= c.torque
    m.actuator_biasprm[:, 1] *= c.torque
    m.actuator_biasprm[:, 2] *= c.kd
    g = bias(setting(c))
    if g and c.loaded:
        from glove_control import Glove

        g = Glove(
            preload() if law is None else law, elastic=c.scale, viscous=1.0 + c.damping
        )
    if g:
        rng = np.random.default_rng(c.seed + 8473)
        k = rng.uniform(1.0 - c.scatter, 1.0 + c.scatter, len(g.indices))
        g.effort *= k[:, None]
        g.energy *= k[:, None]
    return g


def readings(c, n):
    s = np.random.default_rng(c.seed + 89)
    offsets = s.uniform(-c.bias_deg, c.bias_deg, (1, 22))
    return np.deg2rad(offsets + s.normal(0.0, c.noise_deg, (n, 22)))


def measure(q, noise, quantum_deg):
    x = q + noise
    if quantum_deg:
        resolution = np.deg2rad(quantum_deg)
        return np.round(x / resolution) * resolution
    return x


def drive(m, d, u, ff, drive_mode):
    # A hypothetical integrated feedforward drive is modelled as a single
    # affine actuator. Both terms share the ORIGINAL force range. No
    # unconstrained second motor and no generalized applied forces.
    d.ctrl[:] = u
    if drive_mode:
        m.actuator_biasprm[:, 0] = ff


def simulate(
    c,
    mode="local",
    gains=DEFAULT_GAINS,
    *,
    damper=None,
    trajectory=None,
    spiral=None,
    reference_law=None,
    test_spring=None,
):
    if mj.get_mjcb_passive():
        raise RuntimeError("callback must be private to this worker")
    if reference_law is not None or test_spring is not None:
        if reference_law is None or test_spring is None or spiral is not None:
            raise ValueError("Supply distinct plant and controller models together")
        if damper is None:
            raise ValueError("Custom curves need the bare hand and independent damping")
    if spiral is not None:
        from glove_hysteresis import plant
        from glove_hysteresis import reference as spiral_profile

        damper = 0.0 if damper is None else damper
    if damper is not None:
        from glove_torsion import install, profile

        c = replace(c, bare=True, loaded=True)
    tab = calibration(c.bare, c.loaded)
    if damper is not None:
        tab["law"] = (
            profile(damper) if spiral is None else spiral_profile(spiral, damper)
        )
    if reference_law is not None:
        tab["law"] = reference_law
    ctl = Local(tab, mode, gains, dt=0.001 * STEP)
    q, v, a, windows = program(c) if trajectory is None else trajectory
    lead = precompute(c, ctl, q, v, a)
    N = len(q) - 1
    m = scene(setting(c), empty=True)
    assert m.opt.timestep == 0.001
    spring = vary(m, c)
    if test_spring is not None:
        spring = test_spring
    elif spiral is not None:
        spring = plant(c, spiral, damper)
    elif damper is not None:
        damping = install(m, c, damper)
    d = mj.MjData(m)
    d.qpos[:] = q[0]
    mj.mj_forward(m, d)
    obs = readings(c, N)
    x = np.empty_like(q)
    x[0] = d.qpos
    speed, torque, command, feed, trim, sensors, passive = [
        np.zeros((N, 22)) for _ in range(7)
    ]
    clips = np.zeros((N, 22), dtype=bool)
    depth = np.zeros(N)
    limits = m.actuator_forcerange[:, 1]
    lag = c.transmit_ms
    assert lag % STEP == 0 and c.estimate_ms >= 0
    try:
        if spring:
            mj.set_mjcb_passive(spring.passive)
        for i in range(N):
            if i % STEP == 0:
                t = max(i - c.encoder_ms, 0)
                k = min(i + c.estimate_ms + STEP // 2, N)
                y = measure(x[t], obs[i], c.quantum_deg)
                u, ff = ctl.update(
                    y, q[t], q[k], lead[k], age_s=0.001 * (c.encoder_ms + c.estimate_ms)
                )
                # Prime the delay line with the initial rest command.
                sl = slice(i + lag if i else 0, i + lag + STEP)
                command[sl] = u
                feed[sl] = ff
                clips[sl] = ctl.clips
                sensors[i : i + STEP] = y
                trim[i : i + STEP] = ctl.bias
                drive(m, d, command[i], feed[i], mode == "drive")
            mj.mj_step(m, d)
            x[i + 1] = d.qpos
            speed[i] = d.qvel
            torque[i] = d.qfrc_actuator
            if spring:
                passive[i] = spring.last
            elif damper is not None:
                passive[i] = d.qfrc_spring - damping * speed[i - 1]
            depth[i] = -1000 * d.contact.dist.min(initial=0.0)
    finally:
        if spring:
            mj.set_mjcb_passive(None)
    assert not any(w.number for w in d.warning)
    assert not (d.qfrc_applied.any() or d.xfrc_applied.any() or m.neq)
    assert np.max(abs(torque) / limits) < 1.0 + 1e-8
    names = [m.joint(j).name for j in range(22)]
    record = {
        "q": x,
        "reference": q,
        "desired_velocity": v,
        "speed": speed,
        "torque": torque,
        "command": command,
        "feed": feed,
        "trim": trim,
        "sensors": sensors,
        "passive": passive,
        "depth": depth,
        "clips": clips,
    }
    summary = evaluate(
        record,
        windows,
        names,
        np.arange(22) if damper is not None else (ASSISTED if c.loaded else CORE),
    )
    if damper is not None:
        summary["damper"] = damper
    if spiral is not None:
        summary["spiral"] = asdict(spiral)
        if spiral.ratios is None:
            del summary["spiral"]["ratios"]
    summary.update(
        mode=mode,
        case=asdict(c),
        gains=asdict(gains),
        max_effort_ratio=float((abs(torque) / limits).max()),
    )
    return summary, record


def dwell_stats(x, tail, raw, idx):
    z = tail[:, idx]
    low = np.min(z, 0)
    high = np.max(z, 0)
    width = high - low
    # A sinusoid at a non-bin frequency can straddle two bins. Combine
    # a direct peak-to-peak bound with this descriptive spectrum.
    a = np.hanning(len(z))[:, None]
    f = np.fft.rfftfreq(len(z), 0.001)
    fft = 2.0 * abs(np.fft.rfft((z - z.mean(0)) * a, axis=0)) / a.sum()
    fft[(f < 4.0) | (f > 100.0)] = 0.0
    i, j = np.unravel_index(fft.argmax(), fft.shape)
    return {
        "worst_tail_abs_deg": float(abs(z).max()),
        "tail_rms_deg": float(np.mean(z * z) ** 0.5),
        "worst_tail_pp_deg": float(max(width)),
        "pp_joint": int(idx[np.argmax(width)]),
        "peak_hz": float(f[i]),
        "peak_amp_deg": float(fft[i, j]),
        "peak_joint": int(idx[j]),
        "width_deg": width.tolist(),
        "mean_deg": z.mean(0).tolist(),
        "worst_tail_speed_deg_s": float(np.max(abs(raw[:, idx]))),
    }


def evaluate(r, windows, names, ids=CORE):
    q = r["q"]
    ref = r["reference"]
    err = np.rad2deg(q - ref)
    stats = []
    for item in windows:
        i, j, k = item["start"], item["end"], item["stop"]
        move = err[i:j, ids]
        tail = err[max(j, k - 600) : k]
        vel = np.rad2deg(r["speed"][max(j, k - 600) : k])
        step = ref[j, ids] - ref[i, ids]
        # Count excursion beyond the actual final target. Do not call
        # residual undershoot an overshoot. Use true encoder-side motion.
        over = np.rad2deg(q[i:k, ids] - ref[j, ids]) * np.sign(step)
        out = np.flatnonzero(np.max(abs(err[j:k, ids]), axis=1) > 0.25)
        settle = int(out[-1]) + 1 if len(out) else 0
        stats.append(
            dict(
                item,
                movement_rms_deg=float(np.sqrt((move**2).mean())),
                movement_p95_deg=float(np.percentile(abs(move), 95)),
                movement_peak_deg=float(abs(move).max()),
                end_abs_deg=float(abs(err[j, ids]).max()),
                overshoot_deg=float(max(0.0, over.max())),
                settle_ms=settle if settle < k - j else None,
                all_joints_tail_abs_deg=float(abs(tail).max()),
                all_joints_pp_deg=float(np.ptp(tail, axis=0).max()),
                rms_effort_Nm2=float((r["torque"][k - 600 : k] ** 2).sum(1).mean()),
                motor_pp_Nm=float(np.ptp(r["torque"][k - 600 : k], axis=0).max()),
                clips=int(r["clips"][i:k].sum()),
                **dwell_stats(err, tail, vel, ids),
            )
        )
    return {
        "windows": stats,
        "max_velocity_ratio": float((abs(r["speed"]) / SPEED).max()),
        "depth_mm": float(r["depth"].max()),
        "commands": int(len(r["command"]) / STEP),
        "firmware_violations": check_commands(names, r["command"], q),
        "clips": int(r["clips"][::STEP].sum()),
    }


def describe(s):
    v = s["windows"]
    return np.round(
        [
            max(w[key] for w in v)
            for key in (
                "movement_rms_deg",
                "movement_peak_deg",
                "end_abs_deg",
                "overshoot_deg",
                "worst_tail_abs_deg",
                "worst_tail_pp_deg",
                "peak_amp_deg",
                "motor_pp_Nm",
            )
        ]
        + [
            max(w["settle_ms"] if w["settle_ms"] is not None else 9999 for w in v),
            s["clips"],
            s["firmware_violations"],
        ],
        5,
    )
