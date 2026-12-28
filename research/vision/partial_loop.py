"""Independent physical comparison of strict images and calibrated one-sided cues.

Reuses the unchanged simulator and actor. The only difference in the controller
is a proposed 2-D input during scheduled occlusion. Strict image packets and
predicted cues are logged separately to prevent a cue self-confirming later.
"""

import argparse
import json
import multiprocessing as mp
from functools import partial
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import closed_loop
import mujoco as mj
import numpy as np
from bands_development import endpoints, hidden
from calibrated import PARAMETERS, WEIGHTS, RGBTracker, calibrated_model
from closed_loop import ACTOR, ROOT, WristCamera, episode
from partial import infer
from pass_policy import FRAME, LAG, PROBE, Stream
from pen_lab import plant
from pen_protocol import cases, checksum
from rgb_development import OUT as DEV
from rgb_development import layout
from spin_camera import VIEW, W, read

SEED = 83745291
PAIRS = {"opposite": 48, "mixed": 48, "stress": 24}
MODES = ("strict", "half", "triplet")
BASE = ROOT / ".cache/vision"


class Camera(WristCamera):
    """Only the renderer receives qpos. The sensor output is six color blobs."""

    def measure(self, q, mode, t):
        rgb, _ = self.image(q, VIEW, dense=True)
        blocked = hidden(t)
        if blocked and mode in ("strict", "half"):
            rgb[:, : W // 2] = 95
        v = read(rgb)
        if blocked and mode == "triplet":
            v[3:] = 0
        seen = endpoints(v)
        # Drop any residual four-ring information in all *scheduled*
        # missing frames equally, to isolate the one-sided cue.
        self.packet = (v, blocked)
        if blocked:
            seen = np.full((2, 2), np.nan)
        return seen, blocked


class CueStream(Stream):
    def __init__(self, net, memory, *, source, mode, model, parameters, output):
        super().__init__(net, memory)
        self.sensor = source
        self.condition = mode
        self.tracker = RGBTracker(model, parameters, self.mode)
        self.pack = {"strict": [], "cue": [], "features": []}
        output.append(self.pack)
        self.previous = None

    def image(self, exposure, now, endpoints):
        t = now - PROBE
        v, blocked = self.sensor.packet
        cue = None
        if t >= 0:
            self.strict = endpoints.copy()
            self.pack["strict"].append(self.strict.ravel())
            if blocked:
                assert t % FRAME == 0 and 40 <= t < 2700
                # Exposure at t-20. Use the 20 ms forecast issued at t-40.
                # The image being checked has not been given to either net.
                prior = self.tracker.values[(t - 40) // 20]
                cue = infer(v, prior["pose"][0], prior["width"][0], prior["age"] + 20)
                self.pack["features"].append(v)
            self.pack["cue"].append(
                cue.ravel() if cue is not None else np.full(4, np.nan)
            )
        if cue is not None and self.condition != "strict":
            endpoints = cue
        return super().image(exposure, now, endpoints)

    def update(self, ms, q):
        action = super().update(ms, q)
        t = ms - PROBE
        if t >= 0 and t % 20 == 0:
            frame = {} if t % FRAME else {"exposure": t - LAG, "px": self.strict}
            self.tracker.update(t, q[13:], self.previous, **frame)
        if t >= 0 and t % 20 == 16:
            self.previous = action[13:].copy()
        return action


def simulate(m, d, camera, actor, model, parameters, case, sign, mode):
    logs = []
    stream = partial(
        CueStream,
        source=camera,
        mode=mode,
        model=model,
        parameters=parameters,
        output=logs,
    )
    with patch.object(closed_loop, "Stream", stream):
        row, data = episode(m, d, camera, actor, case, sign, mode)
    assert len(logs) == 3
    for k in ("strict", "cue", "features"):
        data[k] = np.stack([np.stack(x[k]) for x in logs])
    assert data["features"].shape == (3, 30, 6, 8)
    cue = np.isfinite(data["cue"]).all(-1)
    assert not (cue & np.isfinite(data["strict"]).all(-1)).any()
    expected = (
        data["strict"]
        if mode == "strict"
        else np.where(cue[..., None], data["cue"], data["strict"])
    )
    np.testing.assert_array_equal(expected.astype("f"), data["px"])
    for j, r in enumerate(row["rows"]):
        r["hints_used"] = int(cue[j].sum()) if mode != "strict" else 0
        r["hints_proposed"] = int(cue[j].sum())
    return row, data


def assignments(phase):
    if phase == "pilot":
        # The original one_side rollout is the fixed reference for this pilot.
        return [(i, c, s, "half") for i, c, s, mode in layout() if mode == "one_side"]
    return [
        (idx, c, sign, mode)
        for idx, (c, sign, mode) in enumerate(
            (c, side, name)
            for c in cases(SEED, PAIRS)
            for side in (-1, 1)
            for name in MODES
        )
    ]


def protocol(phase):
    return {
        "phase": phase,
        "actor": checksum(ACTOR),
        "observer": checksum(WEIGHTS),
        "calibration": checksum(PARAMETERS),
        "scripts": {
            file: checksum(Path(__file__).parent / file)
            for file in (
                "partial_loop.py",
                "partial.py",
                "closed_loop.py",
                "observer.py",
                "calibrated.py",
                "bands_development.py",
            )
        },
        "source": checksum(DEV / "protocol.json")
        if phase == "pilot"
        else cases(SEED, PAIRS),
        "seed": 73081245 if phase == "pilot" else SEED,
        "modes": ["half"] if phase == "pilot" else list(MODES),
        "mujoco": mj.__version__,
        "numpy": np.__version__,
    }


def worker(part):
    out, items = part
    m = plant()
    m.opt.timestep = 0.0005
    d = mj.MjData(m)
    actor = dict(np.load(ACTOR))
    model, parameters = calibrated_model()
    sensor = Camera()
    tic = monotonic()
    try:
        for i, (idx, case, sign, mode) in enumerate(items, 1):
            dest = out / f"{idx:04d}.npz"
            if dest.exists():
                continue
            row, data = simulate(
                m, d, sensor, actor, model, parameters, case, sign, mode
            )
            tmp = dest.with_suffix(".partial.npz")
            np.savez_compressed(tmp, meta=json.dumps(row, allow_nan=False), **data)
            tmp.replace(dest)
            if i % 6 == 0 or i == len(items):
                print(idx, i, len(items), round(monotonic() - tic, 2), flush=True)
    finally:
        sensor.close()


def main(phase, jobs):
    out = BASE / phase
    out.mkdir(parents=True, exist_ok=True)
    file = out / "protocol.json"
    content = json.dumps(protocol(phase), indent=2, allow_nan=False) + "\n"
    if file.exists() and file.read_text() != content:
        raise ValueError("Existing protocol differs")
    file.write_text(content)
    items = assignments(phase)
    with mp.get_context("spawn").Pool(jobs) as pool:
        pool.map(worker, [(out, items[j::jobs]) for j in range(jobs)])
    with (out / "results.jsonl").open("w") as f:
        for idx, c, sign, mode in items:
            with np.load(out / f"{idx:04d}.npz") as z:
                item = json.loads(str(z["meta"]))
                assert item["mode"] == mode and item["group"] == c["group"]
                assert item["pair"] == c["pair"] and item["sign"] == sign
                f.write(str(z["meta"]) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("pilot", "partial"))
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=2)
    args = parser.parse_args()
    main(args.phase, args.jobs)
