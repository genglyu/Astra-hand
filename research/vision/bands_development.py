"""Replay independent RGB development poses to retain per-band features.

These are the same 108 scenes as the post-calibration set. This replay checks
the actual trajectory arrays before adding either masked or unmasked features.
"""

import argparse
import json
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import mujoco as mj
import numpy as np
from closed_loop import ACTOR, ROOT, WristCamera, episode
from observer import accepted
from pen_lab import plant
from pen_protocol import checksum
from rgb_development import OUT as SOURCE
from rgb_development import layout, manifest
from spin_camera import VIEW, W, observe, read

OUT = ROOT / ".cache/vision/bands"
TIMES = np.arange(20, 3360, 40)


def hidden(t):
    return 20 <= t < 2640 and (t - 20) % 480 < 200


def endpoints(v):
    item = observe(v)
    if item is None:
        return np.full((2, 2), np.nan)
    return accepted(item[1][[0, -1]].ravel()).reshape(2, 2)


class RecordBands(WristCamera):
    def measure(self, q, mode, t):
        if t == -100:
            self.recorded = []
        rgb, _ = self.image(q, VIEW, dense=True)
        v = read(rgb)
        if hidden(t):
            rgb[:, : W // 2] = 95
            partial = read(rgb)
        else:
            partial = v
        if t >= 0:
            self.recorded.append(partial)
        blocked = mode == "one_side" and hidden(t)
        return endpoints(partial if blocked else v), blocked


def worker(items):
    m = plant()
    m.opt.timestep = 0.0005
    d = mj.MjData(m)
    camera = RecordBands()
    model = dict(np.load(ACTOR))
    tic = monotonic()
    try:
        for number, (idx, scene, sign, mode) in enumerate(items, 1):
            dest = OUT / f"{idx:04d}.npz"
            if dest.exists():
                continue
            row, data = episode(m, d, camera, model, scene, sign, mode)
            with np.load(SOURCE / dest.name) as z:
                assert json.dumps(row, allow_nan=False) == str(z["meta"])
                for k, values in data.items():
                    np.testing.assert_array_equal(values, z[k])
            v = np.stack(camera.recorded).reshape(3, len(TIMES), 6, 8)
            tmp = dest.with_suffix(".partial.npz")
            np.savez_compressed(tmp, v=v)
            tmp.replace(dest)
            if number % 6 == 0 or number == len(items):
                print(idx, number, len(items), round(monotonic() - tic, 2), flush=True)
    finally:
        camera.close()


def main(jobs):
    assert manifest() == json.loads((SOURCE / "protocol.json").read_text())
    OUT.mkdir(exist_ok=True, parents=True)
    protocol = OUT / "protocol.json"
    p = {
        "source_sha256": checksum(SOURCE / "protocol.json"),
        "reader_sha256": checksum(Path(__file__)),
        "times": TIMES.tolist(),
        "masked_ms": [int(t) for t in TIMES if hidden(t)],
    }
    if protocol.exists():
        assert p == json.loads(protocol.read_text())
    protocol.write_text(json.dumps(p, indent=2) + "\n")
    items = layout()
    with mp.get_context("spawn").Pool(jobs) as pool:
        pool.map(worker, [items[k::jobs] for k in range(jobs)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=2)
    main(parser.parse_args().jobs)
