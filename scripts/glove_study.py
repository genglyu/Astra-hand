"""Paired, gravity-only validation of passive gloves with instrumented gauges."""

import argparse
import json
from dataclasses import replace
from functools import partial
from multiprocessing import get_context
from time import monotonic

import mujoco as mj
import numpy as np
from glove_elastic import OUT, FE, AA, PIP
from glove_model import write_json
from glove_rig import Trial, CONDITIONS, SHAPES, bias, scene, run
from spin import LOW, HIGH
from demo import check_commands


def rne(m, d, q, dq, ddq, dst):
    """Inverse dynamics without contact, actuation or passive forces."""
    d.qpos[:] = q
    d.qvel[:] = dq
    mj.mj_kinematics(m, d)
    mj.mj_comPos(m, d)
    mj.mj_comVel(m, d)
    d.qacc[:] = ddq
    mj.mj_rne(m, d, 1, dst)


class SameLoad:
    """Compare demand at identical motion, including gravity on added mass.

    An offline counterfactual. Use the measured stock actuator torque and
    keep contacts, armature and joint dissipation fixed. Difference RNE
    isolates gravity, coriolis and inertia of the extra bodies. Subtract
    passive effort once. No force or state is injected into the simulator.
    """

    def __init__(self, c, a, stride=20):
        assert c.design == "stock" and not c.cut
        self.i = np.arange(int(a["start"]), int(a["stop"]), stride)
        self.q = a["qpos"][self.i, :22]
        self.v = a["qvel"][self.i - 1]
        self.acc = a["qacc"][self.i]
        self.ref = a["torque"][self.i]
        self.ctrl = a["commands"][self.i]
        self.memo = {}
        self.c = c
        self.names = []
        self.baseline = self.inverse("stock")
        self.results = {}

    def inverse(self, design):
        if design not in self.memo:
            m = scene(replace(self.c, design=design), empty=True)
            d = mj.MjData(m)
            vals = np.empty_like(self.q)
            for i in range(len(vals)):
                rne(m, d, self.q[i], self.v[i], self.acc[i], vals[i])
            self.memo[design] = vals
            self.names = [m.joint(j).name for j in range(22)]
            self.kp = m.actuator_gainprm[:, 0].copy()
            self.limits = m.actuator_forcerange[:, 1].copy()
            self.kd = -m.actuator_biasprm[:, 2].copy()
        return self.memo[design]

    def estimate(self, c):
        assert c.shape == self.c.shape
        glove = bias(c)
        overlay = self.inverse(c.index) - self.baseline
        passive = np.zeros_like(overlay)
        if glove is not None:
            passive[:, glove.indices] = np.array(
                [glove.torque(q, v) for q, v in zip(self.q, self.v, strict=True)]
            )
        net = self.ref + overlay - passive
        actual = self.kp * (self.ctrl - self.q) - self.kd * self.v
        np.testing.assert_allclose(
            actual.clip(-self.limits, self.limits), self.ref, atol=1.0e-9
        )
        cmd = self.q + (net + self.kd * self.v) / self.kp
        rms = np.sqrt((net**2).mean(0))
        orig = np.mean(self.ref**2, axis=0)
        delta = orig - rms**2
        return dict(
            samples=len(self.i),
            joint_rms_Nm=rms.tolist(),
            sum_mean_Nm2=float(rms @ rms),
            signed_mean_Nm=net.mean(0).tolist(),
            peak_Nm=float(abs(net).max()),
            total_reduction_pct=float(100.0 * delta.sum() / orig.sum()),
            reduction_by_group_Nm2={
                k: float(delta[x].sum())
                for k, x in [
                    ("thumb", slice(0, 5)),
                    ("index", slice(5, 9)),
                    ("long_flexion", np.r_[FE[1:], PIP[1:]]),
                    ("long_center", AA[1:]),
                    ("other", [12, 16, 17, 21]),
                ]
            },
            peak_inertial_adjustment_Nm=float(abs(overlay).max()),
            max_effort_ratio=float((abs(net) / self.limits).max()),
            motor_limit_count=int(np.sum(abs(net) > self.limits)),
            angle_violations=check_commands(
                self.names, cmd, np.vstack([self.q, self.q[-1]])
            ),
            box_clips=int(((cmd < LOW) | (cmd > HIGH)).sum()),
            passive_mean_Nm=passive.mean(0).tolist(),
        )


def case(entry, *, folder, stride=20):
    label, c, record = entry
    path = folder / (label + ".json")
    if path.is_file():
        old = json.loads(path.read_text())
        if {"system": "slide", "radius": 24.0, **old["trial"]} == vars(c) and (
            not record or path.with_suffix(".npz").exists()
        ):
            return label, old
        raise RuntimeError(
            f"Use another output directory for a changed experiment: {path}"
        )
    r, a = run(c)
    if c.design == "stock" and not c.cut:
        pair = SameLoad(c, a, stride)
        r["identical"] = {
            k: pair.estimate(replace(c, design=k))
            for k in (*CONDITIONS, "mass_only", "leaf", "side")
        }
    if record:
        np.savez_compressed(
            path.with_suffix(".npz"),
            **{k: np.asarray(v, dtype=np.float64) for k, v in a.items()},
        )
    write_json(path, r)
    return label, r


def scenarios(o):
    if o.phase in ("main", "off", "sensitivity"):
        for shape in SHAPES:
            for design in CONDITIONS:
                s = Trial(
                    shape,
                    design,
                    duration=o.seconds,
                    cut=o.phase == "off",
                    mass=o.mass,
                    ratio=o.ratio,
                    drag=o.drag,
                )
                yield f"{shape}_{design}", s, o.record
    elif o.phase == "ablate":
        for shape in SHAPES:
            for name in (
                "stock",
                "side",
                "leaf",
                "mass_only",
                "free",
                "center",
                "full",
                "unaware",
            ):
                s = Trial(
                    shape,
                    "center" if name == "unaware" else name,
                    fraction=0.0 if name == "unaware" else 1.0,
                    duration=o.seconds,
                    mass=o.mass,
                    ratio=o.ratio,
                    drag=o.drag,
                )
                yield f"{shape}_{name}", s, o.record
    elif o.phase == "grid":
        rng = np.random.default_rng(o.seed)
        for pair in range(o.n):
            for level, shape in enumerate(SHAPES):
                mass = rng.uniform(0.12, 0.36)
                mu = rng.uniform(0.45, 0.86)
                fric = rng.uniform(0.65, 1.35)
                scale = rng.uniform(0.88, 1.12)
                drag = rng.uniform(0.04, 0.62)
                offset = rng.uniform(-0.45, 0.45)
                roll = rng.uniform(-0.014, 0.014)
                for design in CONDITIONS:
                    s = Trial(
                        shape,
                        design,
                        duration=o.seconds,
                        mass=mass,
                        mu=mu,
                        fric=fric,
                        scale=scale,
                        drag=drag,
                        ratio=o.ratio,
                        roll=roll,
                        offset=offset,
                    )
                    yield f"{pair:03}_{shape}_{design}", s, False


def main(o):
    t = monotonic()
    root = o.out or (
        OUT / "bench" / o.phase
        if o.system == "slide"
        else OUT / "clamped" / "bench" / o.system / o.phase
    )
    root.mkdir(parents=True, exist_ok=True)
    entries = [
        (label, replace(c, system=o.system), record)
        for label, c, record in scenarios(o)
    ]
    summary = {}
    with get_context("spawn").Pool(o.jobs) as pool:
        for name, row in pool.imap_unordered(
            partial(case, folder=root, stride=o.stride), entries
        ):
            summary[name] = row
            if len(summary) % 16 == 0 or o.phase != "grid":
                print(
                    len(summary),
                    name,
                    row["held"],
                    row["steady_held"],
                    np.round(
                        [
                            row["hold"]["sum_mean_Nm2"],
                            row["drift_mm"],
                            row["rotation_deg"],
                            row["start_deg"],
                            row["grip_N"],
                            row["index_peak_N"],
                            row["depth_mm"],
                            row["peak_speed_ratio"],
                        ],
                        4,
                    ),
                    row["clips"],
                    row["command_violations"],
                    round(monotonic() - t, 2),
                    flush=True,
                )
    write_json(root / "metrics.json", dict(sorted(summary.items())))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["main", "off", "sensitivity", "ablate", "grid"])
    p.add_argument("--seconds", default=30.0, type=float)
    p.add_argument("--mass", default=0.18, type=float)
    p.add_argument("--drag", default=0.0, type=float)
    p.add_argument("--ratio", default=5.0, type=float)
    p.add_argument("--jobs", default=3, type=int)
    p.add_argument("--n", default=24, type=int)
    p.add_argument("--stride", default=20, type=int)
    p.add_argument("--seed", default=19062848, type=int)
    p.add_argument(
        "--system",
        default="slide",
        choices=["slide", "three", "thumb", "base", "thumb_base"],
    )
    p.add_argument("--record", action="store_true")
    p.add_argument("--out", type=type(OUT))
    main(p.parse_args())
