"""Loaded hold, power-cut and reopening tests with positive closing preload.

Gravity test instruments only. All hand pressure, constraint reaction and
object state channels are diagnostic only. Cut means all 22 motors disabled.
"""

import argparse
import json
from dataclasses import asdict, dataclass, replace
from multiprocessing import get_context
from time import monotonic

import mujoco as mj
import numpy as np
from demo import check_commands
from glove_accuracy import (
    STEP,
    Case,
    calibration,
    drive,
    measure,
    minimum_jerk,
    pose,
    precompute,
    readings,
    reference_model,
    vary,
)
from glove_model import write_json
from glove_preload import ASSISTED, PRE, TAPER, preload
from glove_rig import (
    CLOSED,
    LABELS,
    OFF,
    OPEN_GAUGE,
    Trial,
    ramp,
    rotation_error,
    scene,
)
from glove_servo import CONTACT_GAINS, RESTORE_MS, THUMB_LEAD_MS, Local, authority
from glove_shapes import silhouette
from glove_torsion import install as install_springs
from glove_torsion import profile as torsion_profile
from spin import HIGH, LOW, SPEED

CONTACT = PRE / "contacts"
CUT = 2700
REOPEN = 1300
DWELL = 1800
STIFF = {
    "native": (None, 0, 5.0),
    "firmer": (0.004, 0, 5.0),
    "noslip": (None, 3, 5.0),
    "tangent": (None, 0, 80.0),
}


@dataclass(frozen=True)
class Test:
    shape: str = "cylinder"
    system: str = "preload"
    mode: str = "cut"
    interface: str = "drive"
    solver: str = "native"
    mass: float = 0.18
    mu: float = 0.68
    duration: float = 30.0
    wrist: float = 0.0
    roll: float = 0.0
    offset: float = 0.0
    init: str = "ready"
    seed: int = 117256
    spring: float = 1.0
    scatter: float = 0.0
    viscous: float = 0.0
    loss: float = 1.0
    encoder_ms: int = 2
    transmit_ms: int = 2
    kp: float = 1.0
    kd: float = 1.0
    noise_deg: float = 0.015
    bias_deg: float = 0.010
    quantum_deg: float = 0.02
    radius: float = 24.0

    @property
    def empty(self):
        return self.shape == "empty"

    @property
    def off(self):
        return self.mode != "powered"

    @property
    def ramp_ms(self):
        return RESTORE_MS if self.mode.startswith(("soft_", "stage_")) else 0

    @property
    def lead_ms(self):
        return THUMB_LEAD_MS if self.mode.startswith("stage_") else 0

    @property
    def dark(self):
        return 0 if self.mode.endswith("start_off") else CUT

    @property
    def readings(self):
        return Case(
            seed=self.seed,
            loaded=self.system in ("preload", "taper", "torsion", "spiral"),
            bare=self.system in ("stock", "torsion", "spiral"),
            scale=self.spring,
            scatter=self.scatter,
            damping=self.viscous,
            friction=self.loss,
            wrist=self.wrist,
            noise_deg=self.noise_deg,
            bias_deg=self.bias_deg,
            quantum_deg=self.quantum_deg,
            encoder_ms=self.encoder_ms,
            transmit_ms=self.transmit_ms,
            torque=self.kp,
            kd=self.kd,
        )

    @property
    def scene(self):
        return Trial(
            shape="cylinder" if self.empty else self.shape,
            design="stock" if self.system in ("stock", "torsion", "spiral") else "free",
            system="thumb_base",
            mass=self.mass,
            mu=self.mu,
            ratio=STIFF[self.solver][2],
            cut=self.off,
            duration=self.duration,
            angle=self.wrist,
            fric=self.loss,
            offset=self.offset,
            roll=self.roll,
            radius=self.radius,
        )


class Gauge:
    """Compression between the distal finger bodies and a palm or free load.

    Normal magnitudes are summed once per contact. Opposed_x_N is the
    smaller of the two opposing magnitudes projected onto the palm normal.
    It is not the weight or the actuator effort. For the empty hand only
    DP-to-palm pairs count, with the fifth metacarpal treated as palm.
    """

    def __init__(self, m, empty):
        self.empty = empty
        self.gauge = 0 if empty else m.body("gauge").id
        self.label = np.full(m.nbody, 6, int)
        self.palm = np.zeros(m.nbody, bool)
        self.distal = np.zeros(m.nbody, bool)
        for b in range(m.nbody):
            name = m.body(b).name
            if name.startswith("right_"):
                digit = name.split("_")[1]
                self.label[b] = 0 if digit == "hand" else LABELS.index(digit)
                self.palm[b] = name in ("right_hand_C_MC", "right_pinky_MC")
                self.distal[b] = name.endswith("_DP")
        self.force = np.zeros(6)
        self.axes = m.geom_bodyid
        self.bench = -1 if empty else m.body("bench").id
        self.limit = int(mj.mjtConstraint.mjCNSTR_LIMIT_JOINT)

    def inspect(self, m, d):
        contact = np.zeros(15)
        # 0..6 contact groups, 7..8 +/- normals along palm X,
        # 9/10 max contact depth of hand/load, 11 self pressure unrelated
        # to the measured grip, 12 load to bench, 13 load to floor,
        # 14 number of active normal contacts.
        for j in range(d.ncon):
            con = d.contact[j]
            a, b = self.axes[con.geom]
            mj.mj_contactForce(m, d, j, self.force)
            pressure = self.force[0]
            depth = -con.dist * 1000.0
            if not self.empty and self.gauge in (a, b):
                other = b if a == self.gauge else a
                contact[10] = max(contact[10], depth)
                if other in (0, self.bench):
                    contact[6] += pressure
                    contact[12 if other == self.bench else 13] += pressure
                    continue
                tag = self.label[other]
                direction = -1.0 if a == self.gauge else 1.0
            else:
                contact[9] = max(contact[9], depth)
                if not self.empty:
                    contact[11] += pressure
                    continue
                if self.palm[a] and self.distal[b]:
                    tag = self.label[b]
                    direction = 1.0
                elif self.palm[b] and self.distal[a]:
                    tag = self.label[a]
                    direction = -1.0
                else:
                    contact[11] += pressure
                    continue
            contact[tag] += pressure
            if pressure > 0.01:
                contact[14] += 1
            normal = direction * pressure * con.frame[0]
            contact[7 if normal >= 0.0 else 8] += abs(normal)
        stops = np.zeros(22)
        for k in np.flatnonzero(d.efc_type == self.limit):
            stops[d.efc_id[k]] += abs(d.efc_force[k])
        return contact, stops


def prepare(c, *, reference_law=None, test_spring=None):
    if reference_law is not None or test_spring is not None:
        if reference_law is None or test_spring is None or c.system != "spiral":
            raise ValueError(
                "Provide both a calibrated controller and a separate spiral plant"
            )
        if (
            not getattr(c, "springs", True)
            or getattr(c, "ratios", None) is not None
            or getattr(c, "thumb", 1.0) != 1.0
            or c.spring != 1.0
            or c.scatter
            or c.viscous
        ):
            raise ValueError(
                "Supplied tables must already contain all element scaling and damping"
            )
        if not np.array_equal(reference_law["joints"], ASSISTED) or not np.array_equal(
            test_spring.indices, ASSISTED
        ):
            raise ValueError("Expected the calibrated order of 16 assisted axes")
        if getattr(test_spring, "previous", None) is not None:
            raise ValueError("Reset physical memory before starting a new episode")
    if mj.get_mjcb_passive():
        raise RuntimeError("Process already has a passive callback")
    case = c.readings
    tab = calibration(case.bare, case.loaded)
    # Construct the nominal RNE tree before installing a process-wide callback.
    reference_model(case.bare)
    if getattr(c, "split_reference", False):
        reference_model(case.bare, True)
    m = scene(
        c.scene,
        empty=c.empty,
        shell=getattr(c, "shell", 0),
        split_palm=getattr(c, "split_palm", False),
    )
    ref, noslip, _ratio = STIFF[c.solver]
    if ref:
        m.geom_solref[:, 0] = np.minimum(ref, m.geom_solref[:, 0])
    m.opt.noslip_iterations = noslip
    if c.system == "taper":
        tab["law"] = preload(TAPER)
    physical = vary(m, case, law=tab["law"])
    if c.system == "spiral":
        from glove_hysteresis import (
            Spiral,
            damping_only,
            nominal,
            plant,
            size_elements,
            thumb_variant,
        )

        if reference_law is not None:
            tab["law"] = reference_law
            physical = test_spring
        else:
            cfg = Spiral(model=getattr(c, "model", "memory"), scatter=bool(c.scatter))
            damper = getattr(c, "damper", 0.0)
            thumb = getattr(c, "thumb", 1.0)
            tab["law"] = thumb_variant(nominal(cfg.model, damper), thumb)
            springs = getattr(c, "springs", True)
            if not springs:
                tab["law"] = damping_only(tab["law"])
            ratios = getattr(c, "ratios", None)
            tab["law"] = size_elements(tab["law"], ratios)
            physical = plant(
                case, cfg, damper, thumb=thumb, springs=springs, ratios=ratios
            )
        if getattr(c, "end_stops", False):
            from glove_hysteresis import EndStops

            if getattr(c, "buffer", False):
                raise ValueError("Do not stack local stop designs")
            physical = EndStops(physical, m, getattr(c, "stop_scale", 1.0))
        elif getattr(c, "buffer", False):
            from glove_hysteresis import StopBuffer

            physical = StopBuffer(physical)
    if c.system == "torsion":
        damper = getattr(c, "damper", 1.0)
        tab["law"] = torsion_profile(damper)
        assert physical is None
        install_springs(m, case, damper)
    assert m.opt.timestep == 0.001 and not m.neq and m.nu == 22
    d = mj.MjData(m)
    initial = OPEN_GAUGE.copy()
    if silhouette(c.shape) and c.init == "ready":
        # Clear the maximum lower extension in the pre-grasp.
        # Same initialization for both hands, before any simulation step.
        initial[5] -= 0.045
        initial[11] += 0.40
    if c.init == "extended":
        initial = pose(True, True)[0]
    elif c.init == "flat":
        initial[:] = 0.0
    d.qpos[:22] = initial
    if not c.empty:
        # Avoid a degenerate coplanar pair at t=0. All loads start 0.10 mm
        # above the flat support and settle under gravity before pickup.
        d.qpos[23] = 1.0e-4
        d.qpos[25:29] = [np.cos(0.5 * c.roll), 0.0, np.sin(0.5 * c.roll), 0.0]
    mj.mj_forward(m, d)
    if d.contact.dist.min(initial=0.0) < -0.00001:
        raise ValueError((c, "initial overlap", d.contact.dist.min() * 1000))
    return tab, m, d, physical


def opening(c, ctl, measured, finish=None):
    begin = measured.clip(LOW, HIGH)
    goal = pose(c.interface == "drive", preloaded=True)[0] if finish is None else finish
    # Retraction of the thumb increases clearance at an opposing tip.
    # Keep each stroke's duration unchanged, start the long fingers later.
    wait = np.zeros(22, int)
    wait[5:] = c.lead_ms
    t = (
        np.arange(c.ramp_ms + c.lead_ms + REOPEN + DWELL + 1)[:, None]
        - c.ramp_ms
        - wait
    )
    f, s, a = minimum_jerk(t, REOPEN)
    q = begin + f * (goal - begin)
    v = s * (goal - begin)
    acc = a * (goal - begin)
    lead = precompute(c.readings, ctl, q, v, acc)
    return q, v, lead


def grip_command(obs, j, ctl, drive_mode):
    ref = OPEN_GAUGE + (CLOSED - OPEN_GAUGE) * ramp(j, 700)
    z = np.zeros(22)
    if ctl.glove:
        z[ctl.glove.indices] = -ctl.glove.torque(obs, np.zeros(22))
    if drive_mode:
        return ref, z.clip(-ctl.limit, ctl.limit), 0
    raw = ref + z / ctl.kp
    return (
        raw.clip(LOW, HIGH),
        np.zeros(22),
        int(np.count_nonzero((raw < LOW) | (raw > HIGH))),
    )


def track(ctl, y, goal, lead, j, sample, case, warm, *, blend=0):
    k = min(len(goal) - 1, j + case.estimate_ms + STEP // 2)
    blocked = np.full(22, j < warm) | (abs(y - goal[sample]) > np.deg2rad(3.5))
    u, ff = ctl.update(
        y,
        goal[sample],
        goal[k],
        lead[k],
        force_mask=blocked,
        age_s=0.001 * (case.encoder_ms + case.estimate_ms),
    )
    if blend and warm <= j < warm + blend:
        # The inner loop has already reached most of its authority. Blend
        # in the integral/feedback path to avoid a step in the drive torque.
        base = (lead[k] * ctl.kp).clip(-ctl.limit, ctl.limit)
        ff = base + minimum_jerk(j - warm, blend)[0] * (ff - base)
    return u, ff, int(np.count_nonzero(ctl.clips))


def simulate(c, *, sequence=None, record=None, reference_law=None, test_spring=None):
    """Execute one continuous trial. A sequence sees only encoder samples.

    An optional recorder gets diagnostic contacts *after* stepping. Its
    outputs have no path to the servo or the planner.
    """
    if c.mode not in (
        "cut",
        "powered",
        "start_off",
        "soft_cut",
        "soft_start_off",
        "stage_cut",
        "stage_start_off",
    ) or c.system not in (
        "stock",
        "arch",
        "preload",
        "taper",
        "torsion",
        "spiral",
    ):
        raise ValueError(c)
    if sequence is None and c.empty and not c.mode.endswith("start_off"):
        raise ValueError("No squeezing into a closed empty hand")
    tab, m, d, physical = prepare(
        c, reference_law=reference_law, test_spring=test_spring
    )
    obs = Gauge(m, c.empty)
    drive_mode = c.interface == "drive"
    gains = CONTACT_GAINS[getattr(c, "control", "guarded")]
    ctl = Local(tab, "drive" if drive_mode else "local", gains, dt=0.002)
    start = CUT
    native = c.system == "torsion"
    if native:
        damping = m.dof_damping[:22] - reference_model(True)[0].dof_damping
    stop = CUT + round(1000 * c.duration)
    n = stop + c.ramp_ms + c.lead_ms + REOPEN + DWELL
    strength = np.ones(n)
    if c.ramp_ms:
        strength[stop : stop + c.ramp_ms] = authority(
            np.arange(c.ramp_ms) // STEP * STEP
        )
    fade_ms = getattr(c, "fade_ms", 0)
    if fade_ms:
        if not c.off or c.dark != CUT or fade_ms > CUT or fade_ms % STEP:
            raise ValueError("A drive handover requires a planned, aligned cut")
        # Change motor authority only. The springs, joint damping, stops
        # and all unconstrained degrees of freedom remain on the plant.
        t = np.arange(fade_ms) // STEP * STEP
        strength[CUT - fade_ms : CUT] = minimum_jerk(fade_ms - t, fade_ms)[0]
    q = np.empty((n + 1, m.nq))
    q[0] = d.qpos
    vel, tau, passive, commands, extra, stops, ref = [
        np.zeros((n, 22)) for _ in range(7)
    ]
    sensors = np.zeros((n, 15))
    clips = np.zeros(n, int)
    noise = readings(c.readings, n)
    diagnostics = record(m, n) if record else None
    support_ms = 1050 if sequence is None else sequence.support_ms
    # Some profiles project much farther than the small gauges. Lower
    # both rests clear of the entire rotation envelope before the hold.
    descent = 0.82 if silhouette(c.shape) else 0.218
    if sequence is not None and c.dark:
        if not drive_mode:
            raise ValueError("Ordered cycles use the torque feedforward interface")
        measured = measure(q[0, :22], noise[0], c.quantum_deg)
        close, vc, ac = sequence.closing(measured)
        close_lead = precompute(
            c.readings,
            ctl,
            close,
            vc,
            ac,
            split_palm=getattr(c, "split_reference", False),
        )
    lag = c.transmit_ms
    assert lag % STEP == 0
    limit = m.actuator_forcerange[:, 1].copy()
    kp = m.actuator_gainprm[:, 0].copy()
    kv = -m.actuator_biasprm[:, 2].copy()
    setup = c.readings
    if physical:
        mj.set_mjcb_passive(physical.passive)
    settling = None
    external = 0.0
    try:
        for i in range(n):
            off = c.off and c.dark <= i < stop
            if c.off and i == c.dark:
                m.opt.disableflags |= OFF
                d.ctrl[:] = 0.0
                m.actuator_biasprm[:, 0] = 0.0
            if not c.empty:
                d.mocap_pos[0, 1] = -0.072 - descent * ramp(i - support_ms, 480.0)
            if i == stop:
                m.opt.disableflags &= ~OFF
                # Only measured, delayed encoder data seed the opening.
                first = max(i - c.encoder_ms, 0)
                y0 = measure(q[first, :22], noise[i], c.quantum_deg)
                if sequence is None:
                    goal, _v_goal, lead = opening(c, ctl, y0)
                else:
                    goal, v, acc = sequence.opening(y0)
                    lead = precompute(setup, ctl, goal, v, acc)
                if getattr(c, "stop_compensation", False):
                    from glove_hysteresis import EndStops

                    if not c.end_stops:
                        raise ValueError("Missing local end stops")
                    nominal = EndStops(ctl.glove, reference_model(True)[0])
                    ticks = np.unique(
                        (
                            np.arange(0, len(goal) - 1, STEP)
                            + setup.estimate_ms
                            + STEP // 2
                        ).clip(max=len(goal) - 1)
                    )
                    nominal.compensate(goal, lead, ctl.kp, ticks)
                if getattr(c, "stop_settle", None):
                    from glove_hysteresis import EndStops
                    from glove_trim import Settle

                    if not c.end_stops or c.stop_compensation:
                        raise ValueError("Use one release controller with local stops")
                    settling = Settle(
                        EndStops(ctl.glove, reference_model(True)[0]),
                        goal[-1],
                        c.stop_settle,
                        only=getattr(c, "only_axis", None),
                    )
                ctl.reset()
            if not off and i % STEP == 0:
                t = max(0, i - c.encoder_ms)
                y = measure(q[t, :22], noise[i], c.quantum_deg)
                if i < stop and sequence is not None:
                    sequence.update(y, i, close)
                    if i >= CUT and getattr(sequence, "stabilize", False):
                        u, ff, count = sequence.maintain(
                            ctl, y, i, t, commands[i - 1], extra[i - 1], close_lead
                        )
                    else:
                        u, ff, count = track(ctl, y, close, close_lead, i, t, setup, 0)
                    ref[i : i + STEP] = close[i : i + STEP]
                elif i < stop:
                    u, ff, count = grip_command(y, i, ctl, drive_mode)
                    ref[i : i + STEP] = OPEN_GAUGE + (CLOSED - OPEN_GAUGE) * ramp(
                        i, 700
                    )
                else:
                    j = i - stop
                    u, ff, count = track(
                        ctl,
                        y,
                        goal,
                        lead,
                        j,
                        max(0, t - stop),
                        setup,
                        getattr(c, "feedback_ms", c.ramp_ms or 350),
                        blend=getattr(c, "blend_ms", 0),
                    )
                    if not c.off and hasattr(sequence, "on_release"):
                        # Only actual prior setpoints, the new command and local
                        # encoders are visible at the powered handover.
                        u, ff = sequence.on_release(
                            ctl, y, j, commands[i - 1], extra[i - 1], u, ff
                        )
                    if settling is not None:
                        ff = settling.apply(j, y, ff, ctl.limit)
                    ref[i : i + STEP] = goal[j : j + STEP]
                # Hold the first command through bus delay at power-up.
                sl = slice(
                    i if i in (0, stop) else i + lag,
                    min(i + lag + STEP, (c.dark if c.off else stop) if i < stop else n),
                )
                commands[sl] = u
                extra[sl] = ff
                clips[sl] = count
                alpha = strength[i]
                if (c.ramp_ms and stop <= i <= stop + c.ramp_ms) or (
                    fade_ms and CUT - fade_ms <= i < CUT
                ):
                    # Only reduce the gains of the existing motors.
                    m.actuator_gainprm[:, 0] = alpha * kp
                    m.actuator_biasprm[:, 1] = -alpha * kp
                    m.actuator_biasprm[:, 2] = -np.sqrt(alpha) * kv
                drive(m, d, commands[i], extra[i] * alpha, drive_mode)
            mj.mj_step(m, d)
            q[i + 1] = d.qpos
            vel[i] = d.qvel[:22]
            tau[i] = d.qfrc_actuator[:22]
            if physical:
                passive[i] = physical.last
            if native:
                passive[i] = d.qfrc_spring[:22]
                if i:
                    passive[i] -= damping * vel[i - 1]
            sensors[i], stops[i] = obs.inspect(m, d)
            if diagnostics is not None:
                diagnostics.inspect(m, d, i)
            if i % 16 == 0:
                external = max(
                    external, abs(d.qfrc_applied).max(), abs(d.xfrc_applied).max()
                )
    finally:
        if physical:
            mj.set_mjcb_passive(None)
    expected = (
        strength[:, None] * (kp * (commands - q[:-1, :22]) + extra)
        - np.sqrt(strength[:, None]) * kv * np.vstack([np.zeros(22), vel[:-1]])
    ).clip(-limit, limit)
    if c.off:
        expected[c.dark : stop] = 0.0
        for field in (tau, commands, extra):
            assert not field[c.dark : stop].any()
    err_id = float(abs(tau - expected).max())
    if err_id > 1e-10 or external != 0.0 or any(w.number for w in d.warning):
        raise ValueError((err_id, external))
    raw = {
        "q": q,
        "vel": vel,
        "tau": tau,
        "command": commands,
        "feed": extra,
        "passive": passive,
        "contacts": sensors,
        "stops": stops,
        "ref": ref,
        "start": start,
        "stop": stop,
        "clips": clips,
        "limit": limit,
        "authority": strength,
    }
    if diagnostics is not None:
        raw.update(diagnostics.data)
    info = analyze(c, m, raw)
    info.update(actuator_replay_error_Nm=err_id, external=external)
    return info, raw


def analyze(c, m, r):
    a, b = int(r["start"]), int(r["stop"])
    h = slice(a, b)
    w = slice(b - 1000, b)
    signals = r["contacts"]
    q = r["q"]
    normal = signals[:, :6].sum(1)
    peak = r["limit"]
    finger = np.flatnonzero((normal[b:]) > 0.02)
    release = b + (finger[-1] + 1 if len(finger) else 0)
    tail = slice(-600, None)
    last_error = np.rad2deg(q[-601:-1, :22] - r["ref"][tail])
    motor = r["tau"]
    trace = np.rad2deg(q[b:-1, :22] - r["ref"][b:])
    settled = np.flatnonzero(np.max(abs(trace), axis=1) > 0.25)
    last = ASSISTED
    names = [m.joint(i).name for i in range(22)]
    windows = [] if c.mode.endswith("start_off") else [(0, c.dark if c.off else b)]
    windows.append((b, len(q) - 1))
    violations = sum(
        check_commands(names, r["command"][i:j], q[i : j + 1, :22]) for i, j in windows
    )
    opposed = np.minimum(signals[h, 7], signals[h, 8])
    result = {
        "test": asdict(c),
        "weight_g": float(0.0 if c.empty else 1000 * m.body("gauge").mass[0]),
        "support_peak_N": float(signals[h, 6].max()),
        "min_normal_N": float(normal[h].min()),
        "mean_normal_N": float(normal[h].mean()),
        "final_normal_N": float(normal[w].mean()),
        "normal_by_digit_N": dict(zip(LABELS[:6], signals[w, :6].mean(0).tolist())),
        "final_opposed_x_N": None if c.empty else float(opposed[-1000:].mean()),
        "min_opposed_x_N": None if c.empty else float(opposed.min()),
        "active_contacts_end": int(signals[b - 1, 14]),
        "other_self_peak_N": float(max(signals[:b, 11])),
        "depth_self_mm": float(signals[:b, 9].max()),
        "depth_prop_mm": float(signals[:b, 10].max()),
        "depth_after_release_mm": float(signals[b:, 9].max()),
        "terminal_deg": np.rad2deg(q[b - 100 : b, :22].mean(0)).tolist(),
        "closing_mean_Nm": r["passive"][w].mean(0).tolist(),
        "joint_stop_mean_Nm": r["stops"][w].mean(0).tolist(),
        "joint_stop_peak_Nm": float(r["stops"][:b].max()),
        "motor_peak_hold_Nm": float(abs(motor[h]).max()),
        "motor_rms_hold_Nm": np.sqrt(np.mean(motor[h] ** 2, 0)).tolist(),
        "torque_cost_Nm2": float((motor[h] ** 2).sum(1).mean()),
        "terminal_torque_pp_Nm": float(np.ptp(motor[w], axis=0).max()),
        "terminal_pp_deg": float(np.rad2deg(np.ptp(q[w, :22], axis=0)).max()),
        "speed_ratio": float((abs(r["vel"]) / SPEED).max()),
        "torque_ratio": float((abs(motor) / peak).max()),
        "saturated": int((abs(motor) > peak - 1e-6).sum()),
        "clips": int(r["clips"][::2].sum()),
        "firmware_violations": violations,
        "opened": bool(release <= b + c.ramp_ms + c.lead_ms + REOPEN + DWELL - 600),
        "clear_ms": int(release - b),
        "recovery_ms": c.ramp_ms,
        "long_finger_delay_ms": c.lead_ms,
        "powerup_peak_Nm": float(abs(motor[b : b + 400]).max()),
        "powerup_jump_Nm": float(abs(np.diff(motor[b - 1 : b + 400], axis=0)).max()),
        "powerup_speed_ratio": float((abs(r["vel"][b : b + 400]) / SPEED).max()),
        "powerup_outside_command_count": int(
            check_commands(names, q[b : b + 1, :22], q[b : b + 2, :22])
        ),
        "stroke_peak_assisted_deg": float(
            abs(trace[c.ramp_ms : c.ramp_ms + c.lead_ms + REOPEN, last]).max()
        ),
        "stroke_peak_22_deg": float(
            abs(trace[c.ramp_ms : c.ramp_ms + c.lead_ms + REOPEN]).max()
        ),
        "stroke_rms_assisted_deg": float(
            np.sqrt(
                np.mean(trace[c.ramp_ms : c.ramp_ms + c.lead_ms + REOPEN, last] ** 2)
            )
        ),
        "stroke_rms_22_deg": float(
            np.sqrt(np.mean(trace[c.ramp_ms : c.ramp_ms + c.lead_ms + REOPEN] ** 2))
        ),
        "settle_ms": int(max(0, settled[-1] + 1 - REOPEN - c.ramp_ms - c.lead_ms))
        if len(settled)
        else 0,
        "reopen_tail_pp_deg": float(np.ptp(last_error[:, last], axis=0).max()),
        "reopen_tail_max_abs_deg": float(abs(last_error[:, last]).max()),
        "reopen_all_max_abs_deg": float(abs(last_error).max()),
        "reopen_torque_pp_Nm": float(np.ptp(motor[tail], axis=0).max()),
        "reopen_positive_work_J": float(
            np.maximum(motor[b:] * np.diff(q[b:, :22], axis=0), 0).sum()
        ),
        "reopen_motor_peak_Nm": float(abs(motor[b:]).max()),
        "reopen_torque_cost_Nm2": float((motor[tail] ** 2).sum(1).mean()),
    }
    if c.off:
        result["motor_peak_all_dark_Nm"] = float(abs(motor[c.dark : b]).max())
    if not c.empty:
        dr = 1000 * np.linalg.norm(q[a : b + 1, 22:25] - q[a, 22:25], axis=1)
        angle = rotation_error(q[a : b + 1, 25:], q[a, 25:])
        u = q[a : b + 1, 25:]
        axis = 1.0 - 2.0 * (u[:, 1] ** 2 + u[:, 3] ** 2)
        y = np.c_[
            2.0 * (u[:, 1] * u[:, 2] - u[:, 0] * u[:, 3]),
            axis,
            2.0 * (u[:, 2] * u[:, 3] + u[:, 0] * u[:, 1]),
        ]
        tilt = np.rad2deg(np.arccos((y @ y[0]).clip(-1.0, 1.0)))
        retained = bool(
            not np.any(signals[h, 6] > 0.01)
            and dr.max() < 35.0
            and min(normal[h]) > 1.0
        )
        last_slope = (
            np.linalg.norm(
                q[b - 100 : b, 22:25].mean(0) - q[b - 1000 : b - 900, 22:25].mean(0)
            )
            / 0.9
            * 1000
        )
        result.update(
            drift_mm=float(dr.max()),
            rotation_deg=float(angle.max()),
            inclination_deg=float(tilt.max()),
            final_slope_mm_s=float(last_slope),
            retained=retained,
            aligned=bool(retained and dr.max() <= 10.0 and angle.max() <= 10.0),
            lost_support_ms=int(np.flatnonzero(signals[:a, 6] > 0.01)[-1])
            if np.any(signals[:a, 6] > 0.01)
            else None,
            snapshots={
                str(t): {
                    "mm": float(dr[t * 1000]),
                    "deg": float(angle[t * 1000]),
                    "normal_N": float(normal[a + t * 1000 - 200 : a + t * 1000].mean()),
                }
                for t in (1, 5, 10, 30, 60, 120, 300, 600)
                if t <= c.duration
            },
        )
    else:
        result.update(compresses_palm=bool(normal[h].min() > 1.0))
    return result


def display(x):
    def n(k):
        return round(x.get(k, 0.0) or 0.0, 4)

    return [
        n(k)
        for k in (
            "min_normal_N",
            "final_normal_N",
            "final_opposed_x_N",
            "drift_mm",
            "rotation_deg",
            "depth_self_mm",
            "depth_prop_mm",
            "speed_ratio",
            "reopen_tail_max_abs_deg",
            "reopen_tail_pp_deg",
            "torque_cost_Nm2",
        )
    ] + [x["firmware_violations"], x["saturated"], x["opened"]]


def cases(name, n, seed):
    if name == "empty":
        for init in ("flat", "extended", "ready"):
            for solver in ("native", "firmer", "noslip"):
                for system in ("stock", "arch", "preload"):
                    c = Test(
                        shape="empty",
                        system=system,
                        mode="start_off",
                        solver=solver,
                        duration=12.0,
                        init=init,
                    )
                    yield f"{init}_{solver}_{system}", c, True
    if name == "bench":
        for shape in ("cylinder", "short", "near", "far"):
            for system in ("stock", "arch", "preload"):
                for mode in ("powered", "cut"):
                    yield (
                        f"{shape}_{system}_{mode}",
                        Test(shape=shape, system=system, mode=mode),
                        True,
                    )
            for solver in ("noslip", "tangent", "firmer"):
                yield shape + "_" + solver, Test(shape=shape, solver=solver), True
        for c in (
            Test(mode="start_off"),
            Test(mode="start_off", solver="firmer"),
            Test(mode="cut", interface="local"),
            Test(mode="powered", interface="local"),
            Test(mode="powered", solver="noslip"),
        ):
            yield f"cylinder_{c.mode}_{c.interface}_{c.solver}", c, True
    if name == "long":
        for shape in ("cylinder", "far"):
            for solver in ("native", "noslip"):
                yield (
                    f"{shape}_{solver}",
                    Test(shape=shape, solver=solver, duration=120.0),
                    True,
                )
        yield "cylinder_unpowered", Test(mode="start_off", duration=120.0), True
    if name == "confirm":
        # Disjoint from the 64 paired cases used for release development.
        for label, c, _ in cases("random", n, seed):
            for mode in ("cut", "stage_cut"):
                yield label[:3] + "_" + mode, replace(c, mode=mode), label[:3] == "000"
    if name == "staged":
        for label, c, record in cases("restore", n, seed):
            if c.mode.startswith("soft_"):
                yield (
                    label.replace("soft_", "stage_"),
                    replace(c, mode=c.mode.replace("soft_", "stage_")),
                    record,
                )
    if name == "restore":
        for shape in ("cylinder", "short", "empty"):
            for suffix in ("", "soft_"):
                for api in ("drive", "local"):
                    init = "flat" if shape == "empty" else "ready"
                    mode = suffix + ("start_off" if shape == "empty" else "cut")
                    yield (
                        f"{shape}_{mode}_{api}",
                        Test(shape=shape, mode=mode, init=init, interface=api),
                        True,
                    )
        for label, c, _ in cases("random", n, seed):
            for mode in ("cut", "soft_cut"):
                yield label[:3] + "_" + mode, replace(c, mode=mode), False
    if name == "balance":
        for init in ("flat", "extended", "ready"):
            for solver in ("native", "firmer"):
                for loss in (1.0, 0.0):
                    for system in ("preload", "taper"):
                        c = Test(
                            shape="empty",
                            system=system,
                            init=init,
                            solver=solver,
                            loss=loss,
                            duration=30.0,
                            mode="start_off",
                        )
                        yield f"{init}_{solver}_{system}_{int(loss)}", c, True
        for solver in ("native", "tangent", "noslip"):
            for loss in (1.0, 0.0):
                for system in ("preload", "taper"):
                    c = Test(system=system, solver=solver, loss=loss, duration=30.0)
                    yield f"cylinder_{solver}_{system}_{int(loss)}", c, True
    if name in ("trim", "powered"):
        for label, c, record in cases("random", n, seed):
            if name == "trim":
                for solver in ("noslip", "tangent"):
                    yield label + "_" + solver, replace(c, solver=solver), record
            else:
                for kind in ("stock", "preload"):
                    yield (
                        label[:3] + "_" + kind,
                        replace(c, system=kind, mode="powered"),
                        record,
                    )
    if name in ("random", "paired"):
        rng = np.random.default_rng(seed)
        for i in range(n):
            c = Test(
                duration=30.0,
                seed=seed + i * 101,
                mass=rng.uniform(0.12, 0.3),
                mu=rng.uniform(0.48, 0.84),
                wrist=rng.uniform(-12.0, 12.0),
                radius=rng.uniform(22.0, 24.0),
                roll=rng.uniform(-0.012, 0.012),
                offset=rng.uniform(-0.35, 0.35),
                spring=rng.uniform(0.9, 1.1),
                scatter=0.10,
                viscous=rng.uniform(-0.25, 0.25),
                loss=rng.uniform(0.70, 1.30),
                kp=rng.uniform(0.94, 1.06),
                kd=rng.uniform(0.85, 1.15),
                encoder_ms=int(rng.integers(0, 11)),
                transmit_ms=int(rng.choice([0, 2, 4, 6])),
                noise_deg=rng.uniform(0.005, 0.045),
                bias_deg=rng.uniform(0.0, 0.035),
                quantum_deg=rng.uniform(0.005, 0.065),
            )
            for system in (
                ("stock", "arch", "preload") if name == "paired" else ("preload",)
            ):
                yield f"{i:03}_{system}", replace(c, system=system), i == 0


def process(params):
    dst, reuse, label, c, record = params
    path = dst / (label + ".json")
    archive = dst / (label + ".npz")
    if reuse and path.is_file() and (not record or archive.exists()):
        row = json.loads(path.read_text())
        assert row["test"] == asdict(c)
        return label, row
    row, raw = simulate(c)
    if record:
        np.savez_compressed(archive, **raw)
    write_json(path, row)
    return label, row


def main(o):
    dst = CONTACT / o.phase
    dst.mkdir(exist_ok=True, parents=True)
    t = monotonic()
    entries = [(dst, o.reuse, *v) for v in cases(o.phase, o.n, o.seed)]
    data = {}
    with get_context("spawn").Pool(o.jobs) as pool:
        for label, x in pool.imap_unordered(process, entries):
            data[label] = x
            print(len(data), label, display(x), round(monotonic() - t, 1), flush=True)
    write_json(dst / "metrics.json", dict(sorted(data.items())))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "phase",
        choices=(
            "empty",
            "bench",
            "long",
            "random",
            "paired",
            "balance",
            "restore",
            "staged",
            "confirm",
            "trim",
            "powered",
        ),
    )
    p.add_argument("--seed", type=int, default=134398)
    p.add_argument(
        "--reuse",
        action="store_true",
        help="Reuse existing case files from this code revision only.",
    )
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--n", type=int, default=48)
    main(p.parse_args())
