"""Build joint histories with the original prefix and independent action outcomes."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from pathlib import Path

import mujoco as mj
import numpy as np
import thumb_trials
from thumb_attention import POLICY
from thumb_attention_data import SCALE, average_features, cases, commands, encoders
from thumb_attention_trials import run
from thumb_once import features

ARCHIVE = POLICY.parents[1] / "reports/pen/thumb_attention/dev.csv"


def prefix(case):
    g, s, b = case
    m = copy(thumb_trials.template())
    d, flow = thumb_trials.reset(m, g, s, b)
    q = np.empty((350, 5))
    for i, u in enumerate(commands(1)[:350] / SCALE):
        m.opt.wind[:] = flow[int(i >= 220)]
        d.ctrl[:] = u
        mj.mj_step(m, d, nstep=b)
        q[i] = d.qpos[:5]
    return q, d.qpos.copy()


def test_cases(split="test"):
    if split == "confirm":
        yield from cases(1800000, 128)
        return
    yield from cases(1600000, 256)
    yield from cases(1700000, 96, (("draft", 4), ("light", 4), ("pose", 1)))


def reference(case):
    q, snap = prefix(case)
    d, r = run(case, "C")
    assert d.frames == 1
    np.testing.assert_array_equal(d.snapshot, snap)
    c = d.local.action
    obs = features(d.image)
    rows = []
    for a in sorted({1, 3, c}):
        if a == c:
            t = r
        else:
            other, t = run(case, a)
            np.testing.assert_array_equal(other.snapshot, snap)
            assert other.frames == 0 and other.local.action == a
        rows.append(
            {
                **t,
                "policy": "C" if a == c else "fixed",
                "action": a,
                "frames": int(a == c),
                "x": obs[0] if a == c and obs is not None else "",
                "y": obs[1] if a == c and obs is not None else "",
            }
        )
    return q, rows


def generate(out, split, jobs):
    out.mkdir(exist_ok=True, parents=True)
    blocks = []
    with ProcessPoolExecutor(jobs) as pool:
        if split == "dev":
            with ARCHIVE.open() as f:
                labels = list(csv.DictReader(f))
            batch = list(cases(1200000, 480))
            for (q, _), case, r in zip(
                pool.map(prefix, batch), batch, labels, strict=True
            ):
                _g, s, _b = case
                assert case == (r["group"], int(r["seed"]), int(r["substeps"]))
                window = average_features(encoders(q[-50:], s))
                assert window.tolist() == [int(x) for x in list(r.values())[9:]]
                blocks.append(q)
        else:
            with (out / "reference.csv").open("w", newline="") as f:
                for i, (q, rows) in enumerate(pool.map(reference, test_cases(split))):
                    if not i:
                        w = csv.DictWriter(
                            f, fieldnames=list(rows[0]), lineterminator="\n"
                        )
                        w.writeheader()
                    w.writerows(rows)
                    blocks.append(q)
                    if i % 200 == 0:
                        print(i, flush=True)
                        f.flush()
    np.save(out / (split + ".npy"), np.stack(blocks))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("split", choices=["dev", "test", "confirm"])
    p.add_argument("--jobs", type=int, default=6)
    a = p.parse_args()
    generate(a.out, a.split, a.jobs)
