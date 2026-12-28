"""Independent closed-loop tests with rendered RGB(D) images at their original exposure times."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import argparse
import hashlib
import json
import multiprocessing as mp
from copy import copy
from pathlib import Path
from time import monotonic

import mujoco as mj
import numpy as np
from demo import charge, simulate
from edge import GATES, draw, load
from hand import axis
from optics import RIG, Renderer, measure
from scipy.spatial.transform import Rotation
from sight import sensor_noise, unit
from sight_eval import DEST, angular, stats
from sight_policy import MODES, NET, Clock, Feedback, schedule
from weighted import build, trial


class CameraArray:
    """Image production only. The policy does not have access to simulation history."""

    def __init__(
        self, rig, mode, seed, moved=False, registration=None, save_pixels=None
    ):
        self.rig = rig
        self.mode = mode
        self.seed = seed
        self.roll = Rotation.from_euler(
            "z", np.random.default_rng(seed).uniform(-np.pi, np.pi)
        )
        self.readings = []
        self.times = []
        self.views = []
        self.registration = registration
        self.save_pixels = save_pixels
        self.estimates = {}
        self.shifts = np.zeros((len(RIG), 3))
        if moved:
            ang = np.random.default_rng([seed, 41882]).uniform(0, 2 * np.pi, len(RIG))
            self.shifts = (
                np.stack(
                    [
                        np.array([np.cos(a), np.sin(a), 0.0]) @ lens.basis
                        for a, lens in zip(ang, RIG)
                    ]
                )
                * 0.001
            )

    def capture(self, t, history):
        stamps = schedule(self.mode, GATES.index(t))
        bundle = {}
        log = np.zeros((12, 2, 3), np.float32)
        tlog = np.full(12, -1)
        vlog = np.full(12, -1)
        row = 0
        for c, times in stamps.items():
            if self.registration and c not in self.estimates:
                zero = history[0].copy()
                ori = Rotation.from_quat(zero[25:], scalar_first=True)
                zero[25:] = (ori * self.roll).as_quat(scalar_first=True)
                rgb, _ = self.rig.image(zero, c, shift=self.shifts[c])
                self.estimates[c] = self.registration.estimate(measure(rgb)[1], c)
            records = []
            for s in times:
                if s > t - 20 or s < 0:
                    raise ValueError("Future exposure")
                pose = history[s].copy()
                ori = Rotation.from_quat(pose[25:], scalar_first=True)
                pose[25:] = (ori * self.roll).as_quat(scalar_first=True)
                image, depth = self.rig.image(
                    pose, c, depth=c == 2, shift=self.shifts[c]
                )
                m, h = measure(image, depth)
                if self.save_pixels is None:
                    m = sensor_noise(
                        m, np.random.default_rng([self.seed, c, int(s), 995])
                    )
                else:
                    self.save_pixels[f"rgb_{c}_{s}"] = image.copy()
                    if depth is not None:
                        self.save_pixels[f"depth_{c}_{s}"] = depth.copy()
                records.append((m, h.astype(np.float16)))
                log[row, :, :2] = m[:2, :2]
                log[row, :, 2] = m[:2, 2] > 0
                tlog[row] = s
                vlog[row] = c
                row += 1
            bundle[c] = tuple(np.stack(x)[None] for x in zip(*records))
            if self.registration:
                bundle[c] = self.registration.correct(
                    *bundle[c], c, times // 10, self.estimates[c]
                )
        self.readings.append(log)
        self.times.append(tlog)
        self.views.append(vlog)
        return bundle


def run_feedback(
    rig, m, net, mode, delta, seed, moved=False, registration=None, save_pixels=None
):
    ctrl = Clock(net) if mode == "clock" else Feedback(net, mode)
    camera = (
        None
        if mode == "clock"
        else CameraArray(rig, mode, seed, moved, registration, save_pixels)
    )
    d = mj.MjData(m)
    charge(m, d)
    start = np.r_[-float(m.body("pen").ipos[2]) * axis(d.qpos[25:]), 0.0, 0.0] + delta
    r, data = simulate("charge", m, controller=ctrl, camera=camera, delta=start)
    if camera is None:
        return r, data
    data["camera_view"] = np.array(camera.views)
    obs = data["predicted_state"] = np.array(ctrl.forecasts)
    q = data["qpos"][list(GATES)]
    r["gate_center_mm"] = (
        np.linalg.norm(obs[:, :3] - q[:, 22:25], axis=1) * 1e3
    ).tolist()
    r["gate_axis_deg"] = angular(unit(obs[:, 3:6]), axis(q[:, 25:])).tolist()
    r["inference_us"] = ctrl.cost_us
    return r, data


def init(path, policies):
    global rig, base, net, modes, alignment
    import multiprocessing.util

    rig = Renderer()
    multiprocessing.util.Finalize(rig, rig.close, exitpriority=10)
    base = build()
    assert base.nsensor == base.neq == 0
    net = load(path)
    modes = policies
    assert {mode.split("_")[0] for mode in modes} - {"blind", "clock"} <= set(
        net["modes"]
    )
    alignment = None
    if any(k.endswith("_align") for k in policies):
        from sight_align import Alignment

        alignment = Alignment()


def compare(case):
    seed, d, mass, mu = case
    m = copy(base)
    p = m.body("pen")
    p.inertia[:] *= mass / 14
    p.mass[:] = mass * 0.001
    m.geom("barrel").friction[0] = mu
    mj.mj_setConst(m, mj.MjData(m))
    scores = {}
    for mode in modes:
        if mode == "blind":
            r, _ = trial(m, net, "blind", delta=d, seed=seed)
        else:
            key, _, flag = mode.partition("_")
            r, _ = run_feedback(
                rig,
                m,
                net,
                key,
                d,
                seed,
                bool(flag),
                alignment if flag == "align" else None,
            )
        scores[mode] = {
            k: r[k]
            for k in (
                "passed",
                "turns",
                "choices",
                "gate_center_mm",
                "gate_axis_deg",
                "inference_us",
                "visible_marker_fraction",
                "final_contact_fraction_500ms",
                "max_penetration_mm",
            )
            if k in r
        }
    return {
        "seed": seed,
        "delta": d.tolist(),
        "mass_g": mass,
        "friction": mu,
        "scores": scores,
    }


def report(rows, modes):
    out = {}
    prior = np.asarray([r["scores"]["blind"]["passed"] for r in rows])
    for mode in modes:
        a = [r["scores"][mode] for r in rows]
        hit = np.asarray([r["passed"] for r in a])
        result = {
            "passed": int(hit.sum()),
            "rescued": int((hit & ~prior).sum()),
            "lost": int((~hit & prior).sum()),
            "retained_final": int(
                sum(r["final_contact_fraction_500ms"] > 0.95 for r in a)
            ),
        }
        if mode not in ("blind", "clock"):
            for label in ("gate_center_mm", "gate_axis_deg", "inference_us"):
                result[label] = stats([r[label] for r in a])
            result["choices_per_gate"] = [
                np.bincount([r["choices"][i] for r in a], minlength=10).tolist()
                for i in range(len(GATES))
            ]
        out[mode] = result
    return out


def paired_differences(rows):
    """Resample complete trials to retain the dependence across camera configurations."""
    modes = rows[0]["scores"]
    pairs = [
        ("clock", "mono25"),
        ("mono25", "mono100"),
        ("mono25", "outer50"),
        ("mono25", "rig"),
        ("rgb", "rig"),
    ]
    pairs.extend(
        (mode, mode.removesuffix("_shift") + "_align")
        for mode in modes
        if mode.endswith("_shift")
    )
    result = {}
    for a, b in pairs:
        if a not in modes or b not in modes:
            continue
        diff = np.array(
            [
                int(r["scores"][b]["passed"]) - int(r["scores"][a]["passed"])
                for r in rows
            ]
        )
        changes = (
            np.random.default_rng(92744).choice(diff, (5000, len(diff))).mean(1) * 100
        )
        result[a + "_to_" + b] = {
            "rescued": int((diff == 1).sum()),
            "lost": int((diff == -1).sum()),
            "success_change_pp": float(diff.mean() * 100),
            "paired_bootstrap_95pct_pp": np.percentile(changes, [2.5, 97.5]).tolist(),
        }
    return result


def bench(args):
    with np.load(args.net) as model:
        if not set(args.modes) <= set(model["modes"]):
            raise ValueError("Requested camera configuration is absent from the model")
    if args.mount_test:
        from sight_align import TEMPLATE

        if not TEMPLATE.exists():
            raise FileNotFoundError("Run sight-align --templates before the mount test")
    start = monotonic()
    rng = np.random.default_rng(args.seed + 1)
    cases = [
        (args.seed * 1000 + i, d, g, mu)
        for i, (d, g, mu) in enumerate(
            zip(
                draw(args.n, args.seed),
                rng.uniform(13, 15, args.n),
                rng.uniform(0.65, 0.75, args.n),
            )
        )
    ]
    policies = ("blind", "clock", *args.modes)
    if args.mount_test:
        policies = (
            "blind",
            *[
                mode + suffix
                for mode in args.modes
                for suffix in ("", "_shift", "_align")
            ],
        )
    rows = []
    with mp.get_context("spawn").Pool(
        args.jobs, initializer=init, initargs=(args.net, policies)
    ) as pool:
        for row in pool.imap(compare, cases):
            rows.append(row)
            if len(rows) in (1, args.n) or len(rows) % 16 == 0:
                print(
                    len(rows),
                    {k: v["passed"] for k, v in report(rows, policies).items()},
                    round(monotonic() - start, 1),
                    flush=True,
                )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    result = {
        "seed": args.seed,
        "n": args.n,
        "model_sha256": hashlib.sha256(args.net.read_bytes()).hexdigest(),
        "sensors_in_model": 0,
        "latency_min_ms": 20,
        "summary": report(rows, policies),
        "paired": paired_differences(rows),
        "trials": rows,
    }
    args.out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--seed", type=int, default=342179)
    p.add_argument("--net", type=Path, default=NET)
    p.add_argument("--out", type=Path, default=DEST / "closed_loop.json")
    p.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    p.add_argument("--mount-test", action="store_true")
    args = p.parse_args()
    if args.mount_test and args.out == DEST / "closed_loop.json":
        args.out = DEST / "mount_loop.json"
    if min(args.n, args.jobs) < 1 or args.seed < 0:
        p.error("Need a positive trial and worker count and nonnegative seed")
    if not args.net.exists():
        p.error("Run sight-policy before sight-loop")
    bench(args)
