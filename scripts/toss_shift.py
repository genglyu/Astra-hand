"""Multi-flight sensitivity of the fixed-wrist catch at a single camera and real delays."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from hand import ROOT
from optics import RIG
from pen_lab import BASE, plant
from pen_protocol import checksum, dump
from toss_eval import Palm, scenarios
from toss_lab import SIDE
from toss_series import NUMBER, aggregate, play

SOURCE = ROOT / "models/pen_toss_anchor.npz"
DST = BASE / "toss_shift"
MODES = {
    "nominal": "As trained",
    "stale": "Image sensor delay 60 ms. Omit t=60. At launch use an actual t=-60 exposure.",
    "no_late_rgb": "No t=20 or 60 image, retain encoders at t=80.",
    "camera": "Mount displaced by 1 mm in the image plane.",
    "motor": "Unknown per-joint position gain error up to 7% and drive lag of 6 ms.",
    "contact": "Barrel contact time constant increased from 3 to 4 ms.",
    "tilt": "Wrist held at a 5 degree tilt from the training orientation.",
    "combined": "All physical changes incl camera mount and drive, original 20 ms camera delay.",
}


class WithMount:
    def __init__(self, renderer):
        self.renderer = renderer

    def image(self, *args, **kwargs):
        frame = self.tick % 3
        self.tick += 1
        if self.mode == "no_late_rgb" and frame:
            return np.zeros((360, 480, 3), np.uint8), None
        if self.mode == "stale" and frame == 2:
            return np.zeros((360, 480, 3), np.uint8), None
        kwargs["shift"] = kwargs["shift"] + self.shift
        return self.renderer.image(*args, **kwargs)

    def close(self):
        self.renderer.close()


def fault(m, base, rig, seed, mode):
    rng = np.random.default_rng(seed)
    phi = rng.uniform(0, 2 * np.pi)
    direction = np.array([np.cos(phi), np.sin(phi)])
    rig.shift = 0.0
    rig.mode = mode
    rig.tick = 0
    m.actuator_gainprm[:] = base.actuator_gainprm
    m.actuator_biasprm[:] = base.actuator_biasprm
    m.geom_solref[:] = base.geom_solref
    m.opt.gravity[:] = [-9.81, 0, 0]
    if mode in ("camera", "combined"):
        rig.shift = 0.001 * (direction @ RIG[SIDE].basis[:2])
    if mode in ("motor", "combined"):
        factor = rng.uniform(0.93, 1.07, 22)
        m.actuator_gainprm[:, 0] *= factor
        m.actuator_biasprm[:, 1] *= factor
    if mode in ("contact", "combined"):
        m.geom("barrel").solref[0] = 0.004
    if mode in ("tilt", "combined"):
        a = np.deg2rad(5)
        m.opt.gravity[:] = 9.81 * np.r_[-np.cos(a), direction * np.sin(a)]
    return "delay6" if mode in ("motor", "combined") else "adaptive"


def bench(opt):
    import toss_series

    cfg = {
        "seed": opt.seed,
        "pairs": opt.pairs,
        "cycles": NUMBER,
        "model": checksum(opt.model),
        "driver": checksum(Path(__file__)),
        "scenarios": MODES,
        "plan": "Mirrored mass conditions, shared random draws. All five catches held to the original pose.",
    }
    opt.folder.mkdir(exist_ok=True, parents=True)
    file = opt.folder / "plan.json"
    if file.exists():
        assert json.loads(file.read_text()) == cfg
    else:
        dump(file, cfg)
    net = dict(np.load(opt.model))
    base = plant()
    lab = Palm()
    lab.rig = WithMount(lab.rig)
    t0 = time.monotonic()
    summary = {}
    original = toss_series.OBS
    try:
        for mode in opt.mode or MODES:
            path = opt.folder / (mode + ".json")
            saved = opt.folder / (mode + ".npz")
            if path.exists() and saved.exists():
                rows = json.loads(path.read_text())["records"]
            else:
                rows = []
                traces = []
                toss_series.OBS = (
                    np.array([-60, 20, 60]) if mode == "stale" else original
                )
                for group, i, z, x, seed in scenarios(opt.pairs, opt.seed):
                    run = fault(lab.m, base, lab.rig, seed + 75, mode)
                    row, take = play(lab, net, z, x, seed, run)
                    row.update(
                        group=group,
                        pair=i,
                        sign=int(np.sign(z[1])),
                        z=z,
                        mode=mode,
                        seed=seed,
                    )
                    rows.append(row)
                    assert lab.rig.tick == NUMBER * 3
                    traces.append((take["pixels"], take["encoders"]))
                p, q = zip(*traces, strict=True)
                np.savez_compressed(saved, pixels=p, encoders=q)
                dump(path, {"records": rows})
            summary[mode] = s = aggregate(rows)
            print(
                mode,
                s["all"]["home_consecutive"],
                s["all"]["retrieved_consecutive"],
                round(time.monotonic() - t0),
                flush=True,
            )
            dump(opt.folder / "metrics.json", summary)
    finally:
        toss_series.OBS = original
        lab.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=DST)
    p.add_argument("--model", type=Path, default=SOURCE)
    p.add_argument("--pairs", type=int, default=16)
    p.add_argument("--seed", type=int, default=9371401)
    p.add_argument("--mode", action="append", choices=MODES)
    bench(p.parse_args())
