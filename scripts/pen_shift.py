"""Paired sensitivity of frozen policies to hardware and observation mismatch."""

import argparse
import json
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np
from optics import Renderer
from pen_bench import signed
from pen_judge import EDGE, Trial, digest
from pen_lab import BASE, Q0, plant
from pen_protocol import checksum, dump, protocol
from spin_camera import VIEW

OUT = BASE / "mismatch"
SETTINGS = {
    "nominal": "Original model and camera",
    "mount": "Camera displaced by 1 mm along its image plane",
    "stale": "Frames arrive one extra 40 ms late without retiming the controller",
    "latency": "Motor commands applied 4 ms late, including the initial close",
    "drive": "Each joint has an unknown persistent proportional gain error in [-7%,+7%]",
    "contact": "Contact time constant 4 ms instead of 3 ms",
    "tilted": "Wrist remains fixed at 5 degrees relative to nominal gravity",
    "compound": "Mount, latency, drive gain, contact softness and fixed tilt together",
}


def setup(m, mode, seed):
    from optics import RIG

    rng = np.random.default_rng(seed)
    phi = rng.uniform(0, 2 * np.pi)
    v = np.array([np.cos(phi), np.sin(phi)])
    factor = rng.uniform(0.93, 1.07, 22)
    if mode in ("drive", "compound"):
        m.actuator_gainprm[:, 0] *= factor
        m.actuator_biasprm[:, 1] *= factor
    if mode in ("contact", "compound"):
        m.geom("barrel").solref[0] = 0.004
    if mode in ("tilted", "compound"):
        alpha = np.deg2rad(5)
        m.opt.gravity[:] = 9.81 * np.r_[v * np.sin(alpha), -np.cos(alpha)]
    return 0.001 * (v @ RIG[VIEW].basis[:2]) if mode in ("mount", "compound") else None


class Shift(Trial):
    def render(self, q, t, mode):
        if self.rig is None:
            self.rig = Renderer()
        return self.rig.image(
            q[max(0, t - 40) if mode == "stale" else t],
            VIEW,
            shift=self.shift,
            dense=True,
        )[0]


def delayed(steps):
    fifo = deque([Q0[:22].copy() for _ in range(steps)])

    def act(u, d):
        fifo.append(u.copy())
        return fifo.popleft()

    return act


def report(rows):
    out = {}
    for tag in ["all", "opposite", "mixed"]:
        rr = [r for r in rows if tag == "all" or r["group"] == tag]
        m = np.array([r["success"] for r in rr]).reshape(-1, 3)
        u = np.logical_or.accumulate(m, axis=1)
        out[tag] = {
            "count": len(u),
            "success": m.sum(0).tolist(),
            "within": u.sum(0).tolist(),
            "both": u.reshape(-1, 2, 3).all(1).sum(0).tolist(),
            "first_mae_mm": float(
                np.mean(
                    [abs(r["memory_out"] - r["z"][1]) for r in rr if r["index"] == 0]
                )
            ),
            "slips": int(np.sum([r["slip"] for r in rr])),
            "failure_reasons": dict(
                Counter(
                    r["reasons"][0] for r in rr if not r["success"] and r["index"] > 0
                )
            ),
        }
    return out


def bench(opt):
    dst = opt.folder
    dst.mkdir(parents=True, exist_ok=True)
    cfg = protocol(opt.seed, {"opposite": opt.pairs, "mixed": opt.pairs})
    cfg.update(
        conditions=SETTINGS,
        extra="One persistent mismatch per mirrored pair on every attempt.",
        policy=checksum(opt.model),
        driver=checksum(Path(__file__)),
    )
    path = dst / "protocol.json"
    if path.exists():
        assert json.loads(path.read_text()) == cfg
    else:
        dump(path, cfg)
    engine = Shift(dict(np.load(opt.model)))
    base = plant()
    summary = {}
    tic = time.monotonic()
    try:
        for mode in SETTINGS:
            log = dst / (mode + ".jsonl")
            if log.exists():
                rows = [json.loads(r) for r in log.read_text().splitlines()]
            else:
                rows = []
                for case in cfg["cases"]:
                    m = engine.m
                    m.actuator_gainprm[:] = base.actuator_gainprm
                    m.actuator_biasprm[:] = base.actuator_biasprm
                    m.geom_solref[:] = base.geom_solref
                    m.opt.gravity[:] = base.opt.gravity
                    engine.shift = setup(m, mode, case["seeds"][0] + 272)
                    for sign in (-1, 1):
                        z = signed(case, sign)
                        prior = None
                        for i in range(3):
                            ctrl = (
                                delayed(2) if mode in ("latency", "compound") else None
                            )
                            row, data = engine.run(
                                z,
                                np.asarray(case["x"][i]),
                                case["seeds"][i],
                                prior,
                                mode=mode,
                                controller=ctrl,
                            )
                            row.update(
                                group=case["group"],
                                pair=case["pair"],
                                sign=sign,
                                index=i,
                                z=z,
                                mode=mode,
                            )
                            prior = row["memory_out"]
                            if ctrl:
                                assert np.array_equal(
                                    data["nominal"][:-2], data["commands"][2:]
                                )
                                row["nominal_hash"] = digest(data["nominal"])
                            if sign < 0 and not i:
                                init = row["initial_frame"], row["initial_command"]
                            elif not i:
                                assert init == (
                                    row["initial_frame"],
                                    row["initial_command"],
                                )
                            rows.append(row)
                log.write_text(
                    "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows)
                )
            summary[mode] = report(rows)
            print(
                mode,
                len(rows),
                summary[mode]["all"],
                round(time.monotonic() - tic),
                flush=True,
            )
            dump(dst / "metrics.json", summary)
    finally:
        engine.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder", type=Path, default=OUT)
    ap.add_argument("--seed", type=int, default=17002383)
    ap.add_argument("--pairs", type=int, default=16)
    ap.add_argument("--model", type=Path, default=EDGE)
    bench(ap.parse_args())
