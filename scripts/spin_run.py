"""Continuous 1 kHz dynamics, 500 Hz motor targets. Only delayed RGB frames reach the agent."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import argparse
import json
from pathlib import Path
from time import monotonic

import mujoco as mj
import numpy as np
from demo import check_commands
from hand import ROOT
from scipy.spatial.transform import Rotation
from spin import (
    FINGERS,
    GROUPS,
    HOLD,
    PERIOD,
    SETTLE,
    SPEED,
    cases,
    components,
    digits,
    initial,
    make,
)
from spin_camera import (
    LAGS_MS,
    VIEW,
    Holdover,
    command,
    decide,
    metric_pose,
    observe,
    read,
)
from spin_occlusion import mask

SCENES = (
    "clear",
    "edge",
    "slice",
    "end",
    "mixed",
    "blackout",
    "lost",
    "drop_first",
    "drop_last",
    "reversed",
    "wrong_color",
    "opposite",
    "one_side",
    "bar",
    "blur",
)
MODES = ("fixed", "clock", "camera")
LABELS = ("palm", *FINGERS)


def config(g):
    return ROOT / "models" / f"spin_{g}.npz"


def scene(kind, idx, seed):
    if kind == "blackout":
        return "missing"
    if kind == "mixed":
        if (idx // 3) % 7 == 4:
            return "missing"
        return str(
            np.random.default_rng([seed, idx]).choice(
                ["clear", "edge", "end", "slice", "bar", "one_side", "missing"],
                p=[0.28, 0.15, 0.10, 0.22, 0.11, 0.07, 0.07],
            )
        )
    skip = {"drop_first": 0, "lost": 1, "drop_last": 2}
    if kind in skip:
        return "missing" if idx % 3 == skip[kind] else "clear"
    return kind


def image(rig, q, t, paint, mode, seed):
    def render(j):
        row = q[j].copy()
        if paint:
            row[25:] = (
                Rotation.from_quat(row[25:], scalar_first=True)
                * Rotation.from_euler("z", paint)
            ).as_quat(scalar_first=True)
        return rig.image(row, VIEW, dense=True)[0]

    if mode == "blur":
        return (
            np.mean([render(j) for j in range(t - 2, t + 3)], axis=0)
            .round()
            .astype(np.uint8)
        )
    return mask(render(t), mode, seed)


def diagnose(q, vel, depth, normal):
    _a, _c, phi, radius = components(q)
    advance = (np.unwrap(phi)[-1] - phi[0]) / (2 * np.pi)
    speed = (abs(vel[:, :22]).max(0) / SPEED).max()
    contact = (normal.sum(1) > 0.005).mean()
    metrics = np.array(
        [advance, radius.min(), radius.mean(), speed, depth.max() * 1.0e3, contact]
    )
    good = (
        abs(advance - 1.0) < 0.125
        and radius.min() > 0.08
        and radius.mean() > 0.29
        and speed <= 1.0
        and depth.max() < 0.0013
        and contact > 0.90
    )
    return bool(good), metrics


class Engine:
    def __init__(self, net, vision=True):
        m = self.m = make()
        self.net = net
        self.g = int(net["g"])
        self.inertia = m.body("pen").inertia.copy()
        self.mass = float(m.body("pen").mass[0])
        self.pen = m.geom("barrel").id
        self.parts = np.zeros(m.ngeom, int)
        for j, bi in enumerate(m.geom_bodyid):
            fields = m.body(int(bi)).name.split("_")
            if len(fields) > 1 and fields[1] in FINGERS:
                self.parts[j] = LABELS.index(fields[1])
        self.names = [m.joint(i).name for i in range(22)]
        self.rig = None
        if vision:
            from optics import Renderer

            self.rig = Renderer()

    def close(self):
        if self.rig is not None:
            self.rig.close()
            self.rig = None

    def start(self, row):
        m = self.m
        d = mj.MjData(m)
        body = m.body("pen")
        body.inertia[:] = self.inertia * (row[5] * 0.001 / self.mass)
        body.mass[:] = row[5] * 0.001
        m.geom_friction[self.pen, 0] = row[6]
        mj.mj_setConst(m, d)
        mj.mj_resetData(m, d)
        d.qpos[:] = initial(self.g, row[None])[0, 1:30]
        assert not (
            np.any(d.qvel)
            or np.any(d.xfrc_applied)
            or np.any(d.qfrc_applied)
            or m.neq
            or m.nsensor
        )
        return d

    def run(
        self,
        row,
        n,
        mode="camera",
        scene_name="clear",
        seed=123,
        save_frames=False,
        early=False,
        retain=False,
    ):
        m = self.m
        d = self.start(row)
        net = self.net
        nt = SETTLE + n * PERIOD + HOLD
        q = np.empty((nt + 1, 29))
        q[0] = d.qpos
        vel = np.empty((nt, 28))
        u = np.empty((nt, 22))
        tau = np.empty_like(u)
        depth = np.zeros((nt, 2))
        normal = np.zeros((nt, len(LABELS)))
        shear = np.zeros((*normal.shape, 3))
        force = np.empty(6)
        decisions = []
        memory = Holdover() if retain and mode == "camera" else None
        pixels = np.full((n, 3, 2, 2), np.nan)
        depth_fit = np.full((n, 3, 6), np.nan)
        seen = np.zeros((n, 3, 6), bool)
        inputs = []
        frames = []
        good = []
        stats = []
        ticks = SETTLE + np.arange(1, n + 1) * PERIOD

        def execute(now, cmd):
            for k, targets in enumerate(cmd):
                d.ctrl[:] = targets
                for j in (0, 1):
                    t = now + 2 * k + j
                    mj.mj_step(m, d)
                    q[t + 1] = d.qpos
                    vel[t] = d.qvel
                    u[t] = d.ctrl
                    tau[t] = d.qfrc_actuator[:22]
                    for i, z in enumerate(d.contact):
                        if z.efc_address < 0:
                            continue
                        g1, g2 = z.geom1, z.geom2
                        if self.pen not in (g1, g2):
                            depth[t, 0] = max(depth[t, 0], -z.dist)
                            continue
                        depth[t, 1] = max(depth[t, 1], -z.dist)
                        which = self.parts[g2 if g1 == self.pen else g1]
                        mj.mj_contactForce(m, d, i, force)
                        normal[t, which] += force[0]
                        # World-frame shear on hand, logged only to compare offline sensors.
                        if save_frames:
                            f = force[1:3] @ z.frame.reshape(3, 3)[1:]
                            shear[t, which] += f if g1 == self.pen else -f
            assert not (np.any(d.xfrc_applied) or np.any(d.qfrc_applied))

        execute(0, net["pre"])
        execute(SETTLE, net["entry"])
        total = np.unwrap(components(q[: SETTLE + 1])[2])
        accumulated = (total[-1] - total[0]) / (2 * np.pi)
        for k, tick in enumerate(ticks):
            sl = slice(tick - PERIOD, tick)
            ok, stat = diagnose(
                q[tick - PERIOD : tick + 1], vel[sl], depth[sl], normal[sl]
            )
            accumulated += stat[0]
            ok = ok and abs(accumulated - (k + 1)) < 0.125
            good.append(ok)
            stats.append(stat)
            if early and not ok:
                return {
                    "passed": False,
                    "valid_turns": k,
                    "failure": stat.tolist(),
                    "corrections": sum(bool(b[1].sum() >= 2) for b in decisions),
                }, None
            stage = "brake" if k + 1 == n else "steer"
            if mode == "camera":
                for b, t in enumerate(tick - LAGS_MS):
                    kind = scene(scene_name, k * 3 + b, seed)
                    rgb = image(self.rig, q, t, row[7], kind, [seed, k, b])
                    if save_frames:
                        frames.append(rgb)
                    inputs.append(kind)
                    fit = observe(read(rgb))
                    if fit is None:
                        continue
                    pixels[k, b] = fit[1][[0, -1]]
                    seen[k, b, list(fit[3])] = True
                    ext = metric_pose(fit)
                    if ext is not None:
                        depth_fit[k, b] = np.concatenate(ext)
            action, valid, pose = decide(net, pixels[k], mode, stage)
            if memory is None:
                drive = command(net, stage, action, pose)
            else:
                drive, action = memory.apply(tick, net, stage, action, valid, pose)
            decisions.append((int(action), valid, pose))
            execute(tick, drive)
        if (
            any(w.number for w in d.warning)
            or not np.isfinite(q).all()
            or abs(d.time - nt * 0.001) > 0.0000001
        ):
            raise RuntimeError("Invalid simulation")
        choice, valid, pred = map(np.asarray, zip(*decisions))
        a, c, phi, rad = components(q)
        angle = np.unwrap(phi) / (2 * np.pi)
        t0 = SETTLE
        end = t0 + n * PERIOD
        net_turns = angle[-1] - angle[0]
        err = np.abs((angle[ticks] - angle[0]) - np.arange(1, n + 1))
        span = np.linalg.norm(np.ptp(c[-501:], axis=0)) * 1e3
        drift = np.ptp(angle[-501:]) * 360
        held = (normal[-500:].sum(1) > 0.005).mean()
        ratios = np.max(abs(vel[:, :22]), axis=0) / SPEED
        limits = check_commands(self.names, u, q)
        hit = np.minimum.accumulate(np.asarray(good) & (err < 0.125)).sum()
        stop = abs(net_turns - n) < 0.06 and span < 2.0 and drift < 7.0 and held > 0.95
        passes = (
            hit == n
            and stop
            and limits == 0
            and ratios.max() <= 1.0
            and depth.max() < 0.0013
            and rad.min() > 0.08
            and depth[0].max() < 1.0e-7
        )
        active = slice(t0, end)
        velocity = np.diff(q[:, :22], axis=0)[active]
        work = np.maximum(0.0, tau[active] * velocity)
        du = abs(np.diff(u[active], axis=0))
        by_finger = {}
        for j, (name, sl) in enumerate(zip(FINGERS, GROUPS)):
            by_finger[name] = {
                "work_j": float(work[:, sl].sum() / n),
                "travel_rad": float(abs(velocity[:, sl]).sum() / n),
                "command_travel_rad": float(du[:, sl].sum() / n),
                "contact_pct": float(100.0 * (normal[active, j + 1] > 0.005).mean()),
                "impulse_ns": float(normal[active, j + 1].sum() * 0.001 / n),
            }
        r = {
            "placement": self.g,
            "mode": mode,
            "scene": scene_name,
            "duration_ms": nt,
            "goal": n,
            "gravity": m.opt.gravity.tolist(),
            "physics_hz": 1000,
            "command_hz": 500,
            "mass_g": float(row[5]),
            "friction": float(row[6]),
            "initial": row.tolist(),
            "seed": int(seed),
            "valid_turns": int(hit),
            "net_turns": float(net_turns),
            "turns_at_stop": float(angle[end] - angle[0]),
            "brake_passed": bool(stop),
            "passed": bool(passes),
            "moves": digits(u[t0 + PERIOD : end]) if n > 1 else [],
            "first_cycle": digits(u[t0 : t0 + PERIOD]),
            "brake_action": int(choice[-1]),
            "corrections": int(np.sum(valid[:-1].sum(1) >= 2)),
            "frames": len(inputs),
            "accepted_frames": int(valid.sum()),
            "accepted_depth": int(np.isfinite(depth_fit[:, :, 0]).sum()),
            "choices": np.bincount(choice[:-1], minlength=len(net["steer"])).tolist(),
            "control_violations": limits,
            "peak_speed_ratio": float(ratios.max()),
            "max_overlap_mm": float(depth.max() * 1000),
            "initial_overlap_mm": float(depth[0].max() * 1000),
            "contact_pct": float(100.0 * (normal[active].sum(1) > 0.005).mean()),
            "hold_contact_pct": float(held * 100),
            "hold_span_mm": float(span),
            "hold_angle_span_deg": float(drift),
            "min_projection": float(rad.min()),
            "mean_projection": float(rad[active].mean()),
            "max_cycle_error": float(err.max()),
            "reverse_per_turn": float(
                np.maximum(0.0, -np.diff(angle[t0 : end + 1])).sum() / n
            ),
            "per_finger": by_finger,
            "travel_rad_per_turn": float(abs(velocity).sum() / n),
            "positive_work_j_per_turn": float(work.sum() / n),
            "tau_squared_per_turn": float((tau[active] ** 2).sum() * 0.001 / n),
        }
        result = {
            "qpos": q,
            "qvel": vel,
            "ctrl": u,
            "torque_nm": tau,
            "normal_n": normal,
            "penetration_m": depth,
            "gravity": m.opt.gravity.copy(),
            "parts": np.array(LABELS),
            "joints": np.array(self.names),
            "com_m": c,
            "directed_axis": a,
            "winding": angle,
            "projection": rad,
            "decisions_ms": ticks,
            "exposure_ms": ticks[:, None] - LAGS_MS,
            "action": choice,
            "predicted": pred,
            "accepted": valid,
            "ids": seen,
            "features": pixels,
            "raw_metric": depth_fit,
            "mask": np.asarray(inputs),
            "stats": np.array(stats),
            "row": row,
            "dt": 0.001,
        }
        if save_frames:
            result["shear_n"] = shear
            if frames:
                result["frames"] = np.array(frames)
        return r, result


def save(r, data, folder):
    folder.parent.mkdir(parents=True, exist_ok=True)
    (folder.with_suffix(".json")).write_text(json.dumps(r, indent=2) + "\n")
    np.savez_compressed(folder.with_suffix(".npz"), **data)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--g", type=int, choices=[0, 2], default=2)
    p.add_argument("--model", type=Path)
    p.add_argument("--n", type=int, default=24)
    p.add_argument("--scene", choices=SCENES, default="clear")
    p.add_argument("--mode", choices=MODES, default="camera")
    p.add_argument("--seed", type=int, default=87152)
    p.add_argument("--idx", type=int, default=0)
    p.add_argument("--out", type=Path)
    p.add_argument("--retain", action="store_true")
    x = p.parse_args()
    t = monotonic()
    with np.load(x.model or config(x.g)) as f:
        net = dict(f)
    row = cases(256, x.seed, True)[x.idx]
    sim = Engine(net, x.mode == "camera")
    try:
        r, data = sim.run(
            row, x.n, x.mode, x.scene, x.seed, save_frames=True, retain=x.retain
        )
    finally:
        sim.close()
    if x.out is not None:
        save(r, data, x.out)
    print(
        "Elapsed",
        round(monotonic() - t, 2),
        json.dumps({k: v for k, v in r.items() if k not in ("per_finger", "initial")}),
    )
    return r


if __name__ == "__main__":
    raise SystemExit(not main()["passed"])
