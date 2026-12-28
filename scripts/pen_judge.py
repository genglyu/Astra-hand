"""Continuous 1 kHz trial driver, and scoring isolated from the edge policy."""

import hashlib
from functools import lru_cache

import mujoco as mj
import numpy as np
from demo import check_commands
from hand import ROOT, axis
from optics import Renderer
from pen_air import jump
from pen_lab import U0, configure, plant
from pen_policy import ENC_TIMES, END, FRAME_TIMES, GATES, PERIOD, SETTLE, Attempt
from spin import FWD, SPEED
from spin_camera import VIEW

EDGE = ROOT / "models/pen_adapt.npz"
TICKS = SETTLE + np.arange(1, 6) * PERIOD


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


@lru_cache(maxsize=1)
def joints():
    m = plant()
    return [m.joint(i).name for i in range(22)]


def evaluate(data, z):
    """Separate five complete revolutions from the additional held-stop test."""
    q = data["qpos"]
    v = data["qvel"]
    cmd = data["commands"].repeat(2, axis=0)
    audit = data["audit"]
    depth = np.maximum(-audit[:, 0], 0.0) * 1000
    support = audit[:, 1] > 0.005
    speed = (abs(v[:, :22]) / SPEED).max(1)
    a = axis(q[:, 25:29])
    c = q[:, 22:25] * 1e3 + z[1] * a
    radius = np.hypot(a @ FWD, a[:, 1])
    turns = np.unwrap(np.arctan2(-a[:, 1], a @ FWD)) / (2 * np.pi)
    turns -= turns[0]
    span = np.linalg.norm(np.ptp(c[-501:], axis=0))
    drift = np.ptp(turns[-501:]) * 360.0
    limits = check_commands(joints(), cmd, q)
    reason = []
    pre_depth = pre_speed = 0.0
    initial_depth = depth[0]
    if "approach" in data:
        p = data["approach"]
        initial_depth = -p[0, 58] * 1000.0
        pre_depth = -p[:, 58].min() * 1000.0
        pre_speed = float((abs(p[:, 30:52]) / SPEED).max())
        limits += check_commands(
            joints(),
            np.tile(U0, (len(p), 1)),
            np.vstack([data["start"][1:30], p[:, 1:30]]),
        )
        if pre_depth >= 1.3 or pre_speed > 1.0:
            reason.append("approach_limits")
        if p[-1, 59] <= 0.005:
            reason.append("grip_not_established")
    if initial_depth >= 1.0e-4:
        reason.append("overlap_at_start")
    if limits:
        reason.append("command")

    def check(a, b, name):
        if depth[a:b].max() >= 1.3:
            reason.append("penetration_" + name)
        if speed[a:b].max() > 1.0:
            reason.append("speed_" + name)
        if radius[a : b + 1].min() <= 0.08:
            reason.append("radius_" + name)

    check(0, SETTLE, "catch")
    valid = 0
    stats = []
    for i, stop in enumerate(TICKS):
        name = "turn" + str(i + 1)
        t = stop - PERIOD
        check(t, stop, name)
        delta = turns[stop] - turns[t]
        arc = radius[t : stop + 1]
        contact = support[t:stop].mean()
        if abs(delta - 1) >= 0.125:
            reason.append("local_" + name)
        if abs(turns[stop] - (i + 1)) >= 0.125:
            reason.append("cumulative_" + name)
        if arc.mean() <= 0.29:
            reason.append("mean_" + name)
        if contact <= 0.9:
            reason.append("support_" + name)
        stats.append([delta, turns[stop], arc.min(), arc.mean(), contact])
        if not reason:
            valid += 1
    check(TICKS[-1], END, "stop")
    if abs(turns[-1] - 5) >= 0.06:
        reason.append("final_angle")
    if span >= 2.0:
        reason.append("com_span")
    if drift >= 7.0:
        reason.append("angle_span")
    if support[-500:].mean() <= 0.95:
        reason.append("stop_support")
    dq = np.diff(q[:, :22], axis=0)
    tau = audit[:, 4:]
    return {
        "five": valid == 5,
        "success": not reason,
        "turns": valid,
        "net": float(turns[-1]),
        "reasons": reason,
        "cycles": np.array(stats).tolist(),
        "span_mm": float(span),
        "wobble_deg": float(drift),
        "min_radius": float(radius.min()),
        "peak_depth_mm": float(max(pre_depth, depth.max())),
        "initial_depth_mm": float(initial_depth),
        "peak_speed_ratio": float(max(pre_speed, speed.max())),
        "slip": bool((support[-500:].mean() < 0.5) or c[-1, 2] < 50.0),
        "command_violations": int(limits),
        "positive_work_J": float(np.maximum(0.0, tau * dq).sum()),
        "torque_sq_integral": float((tau * tau).sum() * 0.001),
        "joint_travel_rad": float(abs(dq).sum()),
    }


def air_audit(data, z):
    """Strict offline recapture test. Never consult this information in the policy."""
    # Rows align with the post-integration state and collision check of each step.
    state = np.column_stack([np.arange(SETTLE), data["qpos"][1 : SETTLE + 1]])
    _, ok, supported, stats = jump(
        state[None],
        data["audit"][None, :SETTLE],
        np.asarray(z)[None],
        data["free"][None],
    )
    _, gap, rise, fall, start, end = stats[0]
    pair = data["pair_contact"][-40:].mean()
    initial = bool(data["pair_start"])
    recaught = bool(supported[0] and pair > 0.9 and initial)
    return {
        "recaught": recaught,
        "pair_start": initial,
        "pair_final_fraction": float(pair),
        "flight_ms": int(gap),
        "lift_ms": int(start) if gap else None,
        "touch_ms": int(end + 1) if gap and end + 1 < SETTLE else None,
        "rise_mm": float(rise),
        "fall_mm": float(fall),
        "hop": bool(ok[0] and recaught),
    }


class Trial:
    def __init__(self, net, *, rig=None, model=None):
        self.net = net
        self.rig = rig
        self.m = m = plant() if model is None else model
        self.d = mj.MjData(m)
        self.barrel = m.geom("barrel").id
        self.fingers = np.array(
            [
                1
                if "_ring_" in m.body(i).name
                else 2
                if "_pinky_" in m.body(i).name
                else 0
                for i in m.geom_bodyid
            ],
            dtype=np.uint8,
        )

    def contacts(self):
        geom = self.d.contact.geom
        ids = geom[np.any(geom == self.barrel, axis=1)]
        if not ids.size:
            return True, False
        return False, bool(np.bitwise_or.reduce(self.fingers[ids].ravel()) == 3)

    def render(self, q, t, mode):
        if self.rig is None:
            self.rig = Renderer()

        def get(b):
            return self.rig.image(q[b], VIEW, dense=True)[0]

        if mode == "blur" and t > 0:
            rgb = (
                np.mean([get(b) for b in range(t - 2, t + 3)], axis=0)
                .round()
                .astype(np.uint8)
            )
        else:
            rgb = get(t)
        if mode == "blackout" or (
            mode == "occluded" and (100 <= t <= 180 or (t > 500 and t % 480 == 420))
        ):
            # A foreground strip fixed in image coordinates, no pen pose access.
            rgb[:, 174:282] = 95
        return rgb

    def run(
        self,
        z,
        x,
        seed,
        memory=None,
        *,
        mode="rgb",
        frames=False,
        controller=None,
        pre_ms=0,
    ):
        m, d = self.m, self.d
        configure(m, *z, d=d)
        mj.mj_resetData(m, d)
        d.qpos[:] = x[1:30]
        d.qvel[:] = x[30:58]
        approach = np.empty((pre_ms, 84))
        if pre_ms:
            assert pre_ms >= 40 and pre_ms % 2 == 0 and controller is None
            d.ctrl[:] = U0
            for t in range(pre_ms):
                mj.mj_step(m, d)
                approach[t, 0] = d.time
                approach[t, 1:30] = d.qpos
                approach[t, 30:58] = d.qvel
                approach[t, 58:] = d.sensordata
            pair_start = self.contacts()[1]
            free = np.empty(SETTLE, dtype=bool)
            paired = np.empty(SETTLE, dtype=bool)
        sent = np.empty((END // 2, 22))
        q = np.empty((END + 1, 29))
        q[0] = d.qpos
        v = np.empty((END, 28))
        r = np.empty((END, 26))
        agent = Attempt(self.net, memory)
        rng = np.random.default_rng(seed)
        noise = rng.normal(0.0, 0.00025, 22) + rng.normal(
            0.0, 0.00045, (len(ENC_TIMES), 22)
        )
        records = []
        initial = None
        tick = 0
        for gate in GATES:
            assert tick == gate
            for j, t in enumerate(ENC_TIMES):
                if t <= tick and t not in agent.encoder:
                    agent.joint(t, q[t, :22] + noise[j])
            for t in FRAME_TIMES:
                if (t > tick - 20 and t != 0) or t in agent.rgb_points:
                    continue
                rgb = (
                    self.render(approach[-21:-20, 1:30], 0, mode)
                    if not t and pre_ms
                    else self.render(q, t, mode)
                )
                if not t:
                    initial = digest(rgb)
                if frames:
                    records.append(rgb.copy())
                agent.image(t, rgb)
            block = agent.step(tick)
            for command in block:
                d.ctrl[:] = command if controller is None else controller(command, d)
                sent[tick // 2] = d.ctrl
                for _ in range(2):
                    mj.mj_step(m, d)
                    q[tick + 1] = d.qpos
                    v[tick] = d.qvel
                    r[tick] = d.sensordata
                    if pre_ms and tick < SETTLE:
                        free[tick], paired[tick] = self.contacts()
                    tick += 1
            assert not (np.any(d.xfrc_applied) or np.any(d.qfrc_applied))
        if (
            tick != END
            or abs(d.time - (END + pre_ms) * 0.001) > 1.0e-8
            or any(w.number for w in d.warning)
            or not np.isfinite(q).all()
        ):
            raise RuntimeError("Simulator reset or invalid trial")
        pixels = np.stack([agent.rgb_points[t] for t in FRAME_TIMES])
        encoders = np.stack([agent.encoder[t] for t in ENC_TIMES])
        cmd = sent
        data = {
            "qpos": q,
            "qvel": v,
            "audit": r,
            "commands": cmd,
            "pixels": pixels,
            "encoders": encoders,
            "z": z,
            "start": x,
            "seed": seed,
            "prior": np.nan if memory is None else memory,
        }
        if pre_ms:
            data["approach"] = approach
            data.update(pair_start=pair_start, pair_contact=paired, free=free)
        if controller is not None:
            data["nominal"] = np.vstack(agent.commands)
        if frames:
            data["rgb"] = np.stack(records)
        report = evaluate(data, z)
        if pre_ms:
            report.update(air_audit(data, z))
            report["hop_five"] = report["hop"] and report["five"]
            report["hop_success"] = report["hop"] and report["success"]
        report.update(
            held_policy=agent.held,
            pre_ms=pre_ms,
            memory_in=memory,
            memory_out=agent.next_memory,
            accepted=int(np.isfinite(pixels).all((1, 2)).sum()),
            initial_frame=initial,
            initial_command=digest(cmd[: SETTLE // 2]),
            actions_sha256=digest(cmd),
        )
        return report, data

    def close(self):
        if self.rig is not None:
            self.rig.close()
            self.rig = None
