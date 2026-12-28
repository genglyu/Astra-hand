"""Live sensor ablations on the fixed four-decision catch, with no retraining.

Reuse the exact full-physics evaluator. Intervene *before* the policy to
preserve timing, low-level motor feedback and random draws. The action
comparison independently masks the logged stream at replay time.
"""

import argparse
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import toss_recheck
import toss_series
from pen_crosscheck import Verify, load, read
from pen_judge import digest
from pen_lab import BASE, plant
from pen_protocol import checksum, dump
from toss_eval import Palm
from toss_field import FOLDER, GROUPS, WEIGHT, Screen, cases
from toss_hold import FRAMES, LAND_GATES, TIMES, Landing, replay
from toss_policy import READY

MODES = {
    "feedback": "All measurements",
    "partial": "36 px strip at 60, 100, 140 ms",
    "vision": "All RGB, no high-level joint input",
    "joints": "No RGB, all joint angles",
    "none": "No RGB, no high-level joint input",
    "before": "Only pre-launch images at -20 ms each time, all angles",
    "initial": "Just one image at the first -20 ms, all angles",
    "early": "No images at 100/140/260/300 ms, all angles",
    "late": "No images at 20/60 ms, all angles",
}
DEFAULTS = ("vision", "joints", "none", "before", "initial", "early", "late")


def ablate(p, q, variant):
    p = p.copy()
    if variant in ("vision", "none"):
        q = np.broadcast_to(READY, q.shape)
    if variant in ("joints", "none"):
        p[:] = np.nan
    if variant == "before":
        p[:, 1:] = np.nan
    if variant == "initial":
        p[0, 1:] = np.nan
        p[1:] = np.nan
    if variant == "early":
        p[:, 3:] = np.nan
    if variant == "late":
        p[:, 1:3] = np.nan
    return p, q


def intervention(name):
    class Channels(Landing):
        def target(self, t, frames, enc, *, extracted=False):
            assert extracted
            if name in ("none", "vision"):
                enc = READY
            if (
                name in ("none", "joints")
                or (name == "initial" and (t or self.motor.count))
                or (name == "before" and t)
                or (name == "early" and t > 80)
                or (name == "late" and t == 80)
            ):
                frames = [None] * len(frames)
            return super().target(t, frames, enc, extracted=True)

    return Channels


def verify(net, mode, data):
    p, q = ablate(data["pixels"], data["encoders"], mode)
    return replay(net, p, q, delay=True, extracted=True)


def bench(opt):
    dst = opt.folder
    dst.mkdir(parents=True, exist_ok=True)
    modes = opt.mode or DEFAULTS
    cfg = {
        "seed": opt.seed,
        "groups": list(GROUPS),
        "pairs": opt.pairs,
        "cycles": opt.cycles,
        "model": checksum(opt.model),
        "driver": checksum(Path(__file__)),
        "base": checksum(Path(toss_recheck.__file__)),
        "modes": {k: MODES[k] for k in modes},
        "gates": list(LAND_GATES),
        "images": list(FRAMES),
        "physical": "combined",
        "detail": "Measurement ablations are applied to the learned outer controller only. Position servos are always on. All trials share the original 340 ms settling sequence.",
    }
    f = dst / "protocol.json"
    if f.exists():
        assert cfg == read(f)
    else:
        dump(f, cfg)
    net = load(opt.model)
    orig = plant()
    lab = Palm()
    lab.rig = Screen(lab.rig)
    tic = time.monotonic()
    summary = {}
    test = Verify()
    with ExitStack() as stack:
        stack.callback(lab.close)
        stack.enter_context(patch.object(toss_recheck, "NUMBER", opt.cycles))
        stack.enter_context(patch.object(toss_series, "NUMBER", opt.cycles))
        for mode in modes:
            folder = dst / mode
            folder.mkdir(exist_ok=True)
            rows = folder / "rows.json"
            traces = folder / "signals.npz"
            if rows.is_file() and traces.is_file():
                records = read(rows)["records"]
            else:
                records = []
                signals = []
                with patch.object(toss_recheck, "Landing", intervention(mode)):
                    for g, i, z, x, s in cases(opt.pairs, opt.seed):
                        retain = g == "opposite" and i == 0
                        lab.rig.mask = mode
                        lab.rig.shift_px = int(
                            np.random.default_rng(s + 477).integers(-16, 17)
                        )
                        r, d = toss_recheck.run_trial(
                            lab,
                            orig,
                            net,
                            z,
                            x,
                            s,
                            "combined_feedback",
                            retain,
                            cycles=opt.cycles,
                        )
                        assert lab.rig.tick == opt.cycles * len(TIMES)
                        r.update(group=g, pair=i, sign=int(np.sign(z[1])), mode=mode)
                        records.append(r)
                        signals.append((d["pixels"], d["encoders"]))
                        if retain:
                            np.savez_compressed(
                                folder / f"opposite_{r['sign']:+d}.npz", **d
                            )
                        if i == 0 and z[1] < 0:
                            print(mode, g, round(time.monotonic() - tic), flush=True)
                p, q = zip(*signals, strict=True)
                np.savez_compressed(traces, pixels=p, encoders=q)
                dump(rows, {"records": records})
            assert len(records) == opt.pairs * 2 * len(GROUPS)
            data = load(traces)
            for j, r in enumerate(records):
                u = verify(net, mode, {k: v[j] for k, v in data.items()})
                assert digest(u) == r["action_hash"]
                if r["pair"] == 0 and r["group"] == "opposite":
                    d = load(folder / f"opposite_{r['sign']:+d}.npz")
                    assert np.array_equal(d["commands"], u)
                    test.physics(d, "combined", r["seed"])
            if mode == "none":
                assert len({r["action_hash"] for r in records}) == 1
            ref = FOLDER / mode / "rows.json"
            if (
                mode in ("feedback", "partial")
                and ref.is_file()
                and opt.seed == 90746167
                and opt.cycles >= 5
                and cfg["model"] == read(FOLDER / "protocol.json")["model"]
            ):
                prev = read(ref)["records"]
                index = {(r["group"], r["pair"], r["sign"]): r for r in prev}
                for r in records:
                    k = r["group"], r["pair"], r["sign"]
                    if k in index and index[k]["seed"] == r["seed"]:
                        assert index[k]["throws"] == r["throws"][:5]
            summary[mode] = v = toss_series.aggregate(records)
            print(
                mode,
                v["all"]["home_consecutive"],
                v["all"]["retrieved_consecutive"],
                round(time.monotonic() - tic),
                flush=True,
            )
            dump(dst / "metrics.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=WEIGHT)
    p.add_argument("--seed", type=int, default=90746167)
    p.add_argument("--pairs", type=int, default=24)
    p.add_argument("--cycles", type=int, default=5)
    p.add_argument("--mode", action="append", choices=MODES)
    p.add_argument("--folder", type=Path, default=BASE / "channels")
    bench(p.parse_args())
