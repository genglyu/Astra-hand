"""Image-only, color-band observations in a simulated global-shutter video stream."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import json
import time
from copy import copy

import mujoco as mj
import numpy as np
from cameras import AIM, DIST, FOCAL, HEIGHT, WIDTH
from edge import GATES, load
from marker_camera import CAM_LAGS, Camera, sample_mask
from markers import mark
from weighted import OUTPUT, POLICY, VISUAL, build, trial


def detect(image):
    """RGB input only. All visible pixels vote. No crop or simulator identity mask."""
    r, g, b = image.astype(np.int16).transpose(2, 0, 1)
    result = np.zeros((2, 3), dtype=float)
    for i, contrast in enumerate((b - np.maximum(r, g), np.minimum(r, g) - b)):
        y, x = np.nonzero(contrast > 40)
        if 120 <= len(x) <= 5200:
            result[i] = [x.mean() + 0.5, y.mean() + 0.5, 1]
    return result


class Studio:
    def __init__(self):
        self.m = build()
        m = self.m
        self.d = mj.MjData(m)
        m.vis.global_.offwidth = WIDTH
        m.vis.global_.offheight = HEIGHT
        m.vis.quality.offsamples = 2
        m.vis.global_.fovy = 2 * np.degrees(np.arctan(0.5 * HEIGHT / FOCAL))
        m.geom("barrel").rgba[:] = [0.24, 0.24, 0.26, 1.0]
        m.vis.headlight.ambient[:] = 0.45
        m.vis.headlight.diffuse[:] = 0.68
        self.opt = mj.MjvOption()
        self.opt.geomgroup[3:] = 0
        self.opt.sitegroup[:] = 0
        self.cam = mj.MjvCamera()
        self.cam.lookat[:] = AIM
        self.cam.distance = DIST
        self.cam.elevation = -45
        self.cam.azimuth = 240
        self.renderer = mj.Renderer(m, height=HEIGHT, width=WIDTH)
        self.dq = np.zeros(m.nv)

    def close(self):
        self.renderer.close()

    def render(self, history, t):
        i = int(t)
        f = t - i
        d = self.d
        d.qpos[:] = history[i]
        if f:
            mj.mj_differentiatePos(self.m, self.dq, 1.0, history[i], history[i + 1])
            mj.mj_integratePos(self.m, d.qpos, self.dq, f)
        mj.mj_fwdPosition(self.m, d)
        self.renderer.update_scene(d, camera=self.cam, scene_option=self.opt)
        self.renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        mark(self.renderer.scene, d.qpos, "weighted", rgb_test=True)
        return self.renderer.render()

    def exposure(self, history, t, ms, substeps=None):
        # Midpoint integration of RGB values. Nominal timestamp is the midpoint.
        n = substeps or max(2, int(np.ceil(ms)))
        if not 0 < ms <= 10 or t - ms / 2 < 0 or t + ms / 2 > len(history) - 1:
            raise ValueError("Exposure must fit within the available history")
        acc = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint16)
        for delta in ((np.arange(n) + 0.5) / n - 0.5) * ms:
            acc += self.render(history, t + delta)
        return (acc // n).astype(np.uint8)

    def calibrate(self, reference):
        # One prior open-loop recording estimates the phase-dependent difference between
        # a visible cylindrical band centroid and the corresponding axis point.
        sensor = Camera(self.m)
        table = {}
        for g in GATES:
            stamps = g - CAM_LAGS
            axis_uv = sensor.detect(reference[stamps])
            for t, ideal in zip(stamps, axis_uv):
                obs = detect(self.exposure(reference, t, 0.2))
                if not np.all(obs[:, 2] * ideal[:, 2]):
                    raise ValueError("Calibration marker missing")
                table[t] = obs[:, :2] - ideal[:, :2]
        return table


class Shutter:
    def __init__(self, rig, mode, exposure, bias):
        self.rig = rig
        self.period = VISUAL[mode]
        self.exposure = exposure
        self.bias = bias
        self.times = []
        self.readings = []
        self.raw = []

    def capture(self, gate, history):
        ticks = gate - CAM_LAGS[sample_mask(gate, self.period)]
        measured = np.array(
            [detect(self.rig.exposure(history, t, self.exposure)) for t in ticks]
        )
        self.raw.append(measured.copy())
        if self.bias is not None:
            measured[:, :, :2] -= (
                np.array([self.bias[t] for t in ticks]) * measured[:, :, 2:3]
            )
        self.times.append(ticks)
        self.readings.append(measured)
        return measured


def evaluate(rig, ref, exposure, bias, mode, net):
    m = copy(rig.m)
    p = m.body("pen")
    p.inertia[:] *= ref["mass_g"] / 14.0
    p.mass[0] = ref["mass_g"] * 0.001
    m.geom("barrel").friction[0] = ref["friction"]
    mj.mj_setConst(m, mj.MjData(m))
    camera = Shutter(rig, mode, exposure, bias)
    r, d = trial(m, net, mode, seed=ref["seed"], delta=ref["delta"], sensor=camera)
    # Ground truth below is used only after the controller has finished.
    times = np.array(camera.times)
    estimate = d["camera_px"]
    ideal = Camera(rig.m).detect(d["qpos"][times])
    ok = (ideal[..., 2] > 0) & (estimate[..., 2] > 0)

    def errors(measured):
        return np.linalg.norm(measured[..., :2] - ideal[..., :2], axis=-1)[ok].tolist()

    return {
        "seed": r["seed"],
        "passed": r["passed"],
        "turns": r["turns"],
        "choices": r["choices"],
        "kept": int(ok.sum()),
        "total": ok.size,
        "raw_error_px": errors(np.array(camera.raw)),
        "error_px": errors(estimate),
    }


def run(n):
    rig = Studio()
    try:
        net = load(POLICY)
        with np.load(OUTPUT / "weighted.npz") as example:
            ref = example["qpos"]
        bias = rig.calibrate(ref)
        source = json.loads((OUTPUT / "weighted_bench.json").read_text())
        rng = np.random.default_rng(6832)
        indices = rng.permutation(source["n"])[:n]
        start = time.monotonic()
        report = {
            "n": len(indices),
            "indices": indices.tolist(),
            "benchmark_seed": source["seed"],
            "summary": {},
            "trials": {},
        }
        summary = report["summary"]
        for i in [0, 1, 3, 5]:
            selected = [source["trials"][j][i] for j in indices]
            summary[selected[0]["policy"]] = {
                "passed": sum(row["passed"] for row in selected)
            }
        for mode, exposure, cal in [
            ("vision25", 0.2, False),
            ("vision25", 0.2, True),
            ("vision25", 8.0, True),
            ("vision", 0.2, True),
            ("vision", 8.0, True),
        ]:
            name = f"rgb_{1000 // VISUAL[mode]}fps_{exposure:g}ms" + (
                "" if cal else "_raw"
            )
            rows = []
            for j in indices:
                first = source["trials"][j][0]
                rows.append(
                    evaluate(rig, first, exposure, bias if cal else None, mode, net)
                )
                if len(rows) % 16 == 0:
                    print(
                        round(time.monotonic() - start, 1),
                        name,
                        len(rows),
                        sum(row["passed"] for row in rows),
                        flush=True,
                    )
            report["trials"][name] = rows
            summary[name] = {
                "passed": sum(row["passed"] for row in rows),
                "detection_fraction": sum(row["kept"] for row in rows)
                / sum(row["total"] for row in rows),
                "p95_px": float(
                    np.percentile(np.concatenate([row["error_px"] for row in rows]), 95)
                ),
                "raw_p95_px": float(
                    np.percentile(
                        np.concatenate([row["raw_error_px"] for row in rows]), 95
                    )
                ),
            }
            print(name, summary[name], flush=True)
        (OUTPUT / "rgb_bench.json").write_text(json.dumps(report, indent=1) + "\n")
    finally:
        rig.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=64)
    opt = p.parse_args()
    if opt.n < 1:
        p.error("Use --n >= 1")
    run(opt.n)
