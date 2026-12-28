"""Use two delayed head images per exposure to command a free, off-center pen."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import argparse
import json
from time import monotonic

import numpy as np
from spin import cases, initial
from spin_camera import LAGS_MS, Holdover, command, decide, read
from spin_stop import PATH
from t800_camera import Head
from t800_fit import endpoints, estimate
from t800_model import CACHE, OUT, build
from t800_plan import sample_plan
from t800_trial import HOLD, PERIOD, SETTLE, axis, evaluate, simulate


class Segment:
    def __init__(self, stereo=True, retain=True):
        with np.load(PATH) as z:
            self.net = dict(z)
        self.memory = Holdover() if retain else None
        self.stereo = stereo

    def decide(self, t, frames, stop=False):
        points = []
        geometry = []
        support = []
        elapsed = monotonic()
        for stamp in t - LAGS_MS:
            images, rot, org, pc, f = frames[stamp]
            obs = np.stack([read(im) for im in (images if self.stereo else images[:1])])
            fit = estimate(obs, rot, org, pc, f, self.stereo)
            points.append(endpoints(fit))
            geometry.append(
                np.r_[fit[0], fit[1]] if fit is not None else np.full(6, np.nan)
            )
            support.append(
                np.pad(fit[2], ((0, 2 - len(fit[2])), (0, 0)))
                if fit is not None
                else np.zeros((2, 6), bool)
            )
        stage = "brake" if stop else "steer"
        pixels = np.stack(points)
        action, valid, pred = decide(self.net, pixels, "camera", stage)
        if self.memory is None:
            drive = command(self.net, stage, action, pred)
        else:
            drive, action = self.memory.apply(t, self.net, stage, action, valid, pred)
        return drive.repeat(2, axis=0), {
            "pixels": pixels,
            "geometry": np.stack(geometry),
            "support": np.stack(support),
            "action": action,
            "accepted": valid,
            "prediction": pred,
            "processing_ms": (monotonic() - elapsed) * 1000.0,
        }

    def opening(self):
        return np.vstack((self.net["pre"], self.net["entry"])).repeat(2, axis=0)


class Loop(Segment):
    def __init__(self, lens, stereo=True, retain=True, mode="standard"):
        super().__init__(stereo, retain)
        self.lens = lens
        self.log = []
        self.mode = mode

    def sense(self, t, buffer, stop):
        # Only the renderer knows free-body poses. The agent is passed a pair of
        # RGB crops, image intrinsics and camera-to-wrist encoder transforms.
        samples = {}
        j = len(self.log)
        for stamp in t - LAGS_MS:
            data = self.lens.pair(buffer[stamp], stereo=self.stereo)
            rgb = data["images"]
            if self.mode == "blackout" or (self.mode == "gap" and j % 7 == 4):
                rgb[:] = 0
            if self.mode == "middle" and stamp == t - 60:
                rgb[:] = 0
            samples[stamp] = (
                rgb,
                data["rot"],
                data["org"],
                data["principal"],
                self.lens.focal,
            )
        drive, z = self.decide(t, samples, stop)
        z.update(
            dict(
                zip(
                    ("rgb", "rot", "org", "principal", "focal"),
                    map(np.stack, zip(*samples.values())),
                )
            )
        )
        z["exposure_ms"] = t - LAGS_MS
        z["tick_ms"] = t
        self.log.append(z)
        return drive


def stats(r, d, z):
    idx = z["exposure_ms"]
    truth = d["local"][idx]
    u = axis(truth[..., 25:])
    g = z["geometry"]
    valid = np.isfinite(g).all(axis=-1)
    err = np.linalg.norm(g[..., :3] - truth[..., 22:25], axis=-1) * 1000.0
    ang = np.degrees(np.arccos(np.clip(np.sum(g[..., 3:] * u, axis=-1), -1.0, 1.0)))
    good = z["accepted"]
    speed = z["processing_ms"]

    def quant(x):
        return np.percentile(x[valid], [50, 95, 100]).tolist() if valid.any() else None

    r.update(
        camera={
            "exposures": int(idx.size),
            "reconstructed": int(valid.sum()),
            "used_after_gate": int(good.sum()),
            "decisions": len(good),
            "updates": int((good[:-1].sum(1) >= 2).sum()),
            "holdovers": int((z["action"] == 15).sum()),
            "timing_fallback": int((z["action"][:-1] == 13).sum()),
            "wrong_side": int((ang[valid] > 90.0).sum()),
            "above_5mm_or_3deg": int(((err[valid] > 5.0) | (ang[valid] > 3.0)).sum()),
            "position_mm_p50_p95_max": quant(err),
            "axis_deg_p50_p95_max": quant(ang),
            "decision_ms_p50_p95_max": np.percentile(speed, [50, 95, 100]).tolist(),
        }
    )
    d.update(center_error_mm=err, axis_error_deg=ang)
    d.update(z)


def run(n=10, setup="stereo", scale=1.0, lens=None, report=True):
    if lens is None:
        with HeadContext() as eye:
            return run(n, setup, scale, eye, report)
    live = Loop(lens, stereo=setup != "mono", mode=setup)
    m = build("pen", False, dual=False)
    row = cases(1, 87152, True)[0]
    q0 = initial(2, row[None])[0, 1:30]
    nt = SETTLE + PERIOD * n + HOLD
    plan = sample_plan(m, "pen", nt, scale)
    d = simulate(m, "pen", q0, np.empty((nt, 22)), plan, controller=live)
    r = evaluate(m, "pen", d, {"goal": n})
    z = {key: np.array([item[key] for item in live.log]) for key in live.log[0]}
    stats(r, d, z)
    r.update(observation=setup, goal=n, plan_scale=scale)
    if report:
        print(
            setup,
            n,
            r["passed"],
            r["valid_turns"],
            round(r["turns"], 4),
            r["camera"],
            flush=True,
        )
    return r, d


class HeadContext:
    def __enter__(self):
        self.lens = Head()
        return self.lens

    def __exit__(self, *args):
        self.lens.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "modes", nargs="+", choices=["stereo", "mono", "middle", "gap", "blackout"]
    )
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--publish", action="store_true")
    opts = p.parse_args()
    folder = OUT if opts.publish else CACHE
    folder.mkdir(exist_ok=True, parents=True)
    with HeadContext() as lens:
        for key in opts.modes:
            r, d = run(opts.n, key, opts.scale, lens)
            path = folder / f"loop_{key}{opts.n}"
            keep = [
                "qpos",
                "palm",
                "normal_n",
                "ctrl",
                "dt",
                "exposure_ms",
                "tick_ms",
                "rot",
                "org",
                "principal",
                "focal",
                "rgb",
                "action",
                "accepted",
                "geometry",
                "prediction",
                "support",
                "pixels",
                "center_error_mm",
                "axis_error_deg",
                "processing_ms",
                "torque_nm",
            ]
            np.savez_compressed(path.with_suffix(".npz"), **{k: d[k] for k in keep})
            path.with_suffix(".json").write_text(json.dumps(r, indent=2) + "\n")
