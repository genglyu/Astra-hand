"""Offline verification from the frozen tapes, with no MuJoCo step or rendering."""

import argparse
import json
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from glove_torsion import ASSISTED
from pen_bench import signed
from pen_judge import digest
from pen_lab import plant
from pen_protocol import checksum, dump
from pen_retry import verify_row
from spiral_drive import QUANTUM, Bias, estimate
from spiral_spin import (
    BAL,
    EDGE,
    END,
    MS,
    OUT,
    PERIOD,
    RESTART,
    SETTLE,
    SPAN,
    effort,
    tag,
)


@lru_cache(maxsize=1)
def setup():
    return (plant(), *(dict(np.load(path)) for path in (EDGE, RESTART, BAL)))


@lru_cache(maxsize=144)
def fit(unit, mode):
    return estimate(unit, mode)


def samples(q, seed):
    rng = np.random.default_rng(seed)
    offset = rng.normal(0, 0.00025, 22)
    raw = q[:-1:2, :22] + offset + rng.normal(0, 0.00045, q[:-1:2, :22].shape)
    return np.rint(raw / QUANTUM) * QUANTUM


def check(job):
    folder, c, s, m = job
    key = tag(c, s, m)
    data = folder / "trials" / key
    path = data.with_suffix(".npz")
    row = json.loads(data.with_suffix(".json").read_text())
    assert (
        row["seed"] == c["seeds"][0]
        and row["group"] == c["group"]
        and row["pair"] == c["pair"]
        and row["unit"] == c["unit"]
        and row["sign"] == s
        and row["mode"] == m
    )
    assert np.array_equal(row["z"], signed(c, s))
    assert checksum(path) == row["trace_sha256"]
    model, net, again, probe = setup()
    with np.load(path, allow_pickle=False) as tape:
        q = tape["qpos"]
        y = tape["encoder_500"]
        bias = tape["bias"]
        passive = tape["passive"]
        tau = tape["motor"]
        start = tape["start"]
        commands = verify_row(net, again, probe, row, tape)
        assert np.array_equal(commands, tape["commands"])
    assert np.array_equal(start, c["x"][0]) and np.array_equal(q[0], start[1:30])
    assert q.shape == (MS + 1, 29) and commands.shape == (MS // 2, 22)
    ff = bias.repeat(2, axis=0)
    for name, array in [
        ("state", q),
        ("applied", commands),
        ("tau", tau),
        ("passive", passive),
        ("ff", ff),
    ]:
        assert digest(array) == row[name + "_sha256"], (key, name)
    free = np.setdiff1d(np.arange(22), ASSISTED)
    assert not ff[:, free].any() and not passive[:, free].any()
    if m == "stock":
        assert not passive.any()
    gain = -model.actuator_biasprm[:22, 2].copy()
    table = fit(row["unit"], m)
    if table is None:
        assert not y.any() and not ff.any()
    else:
        assert np.array_equal(y, samples(q, row["seed"]))
        controller = Bias(table)
        assert np.array_equal(
            np.array([controller.tick(z) for z in y]), bias[:, ASSISTED]
        )
        if m not in ("static", "dryfit"):
            gain[ASSISTED] -= table["Ns"]
    # Back out hinge speeds before the step from integrated positions.
    v = np.vstack([start[30:52], np.diff(q[:-1, :22], axis=0) * 1000])
    ref = np.clip(commands, *model.actuator_ctrlrange[:22].T).repeat(2, axis=0)
    raw = (ref - q[:-1, :22]) * model.actuator_gainprm[:22, 0] + ff - v * gain
    limited = np.clip(raw, *model.actuator_forcerange[:22].T)
    err = float(abs(limited - tau).max())
    assert err < 1e-10 and row["drive_error_Nm"] < 1e-12, (key, err)
    drive = SimpleNamespace(
        tau=tau, passive=passive, clips=np.count_nonzero(raw != limited, axis=1)
    )
    assert effort(drive, q, 0, MS) == row["session"]
    for i, a in enumerate(row["attempts"]):
        t = SPAN + END * i
        b = t + SETTLE
        end = b + PERIOD * 5
        for k, lo, hi in (
            ("effort", t, t + END),
            ("spin", b, end),
            ("brake", end, t + END),
        ):
            assert effort(drive, q, lo, hi) == a[k], (key, k)
    return key, err, row["trace_sha256"]


def jobs(folder):
    plan = json.loads((folder / "protocol.json").read_text())
    return [
        (folder, c, s, m) for c in plan["cases"] for s in (-1, 1) for m in c["modes"]
    ]


def main(o):
    tasks = jobs(o.folder)
    if o.limit:
        tasks = tasks[: o.limit]
    with get_context("spawn").Pool(o.jobs) as pool:
        log = []
        for i, r in enumerate(pool.imap(check, tasks), 1):
            log.append(r)
            if i % 50 == 0 or i == len(tasks):
                print(i, r[0], max(x[1] for x in log), flush=True)
    if not o.limit:
        dump(o.folder / "checked.json", log)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=OUT / "bench")
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--limit", type=int, default=0)
    main(p.parse_args())
