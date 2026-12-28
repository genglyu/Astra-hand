"""Continuous nominal long run with a compact, independently replayable control record."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from spin import DIR, HOLD, PERIOD, SETTLE, cases, components
from spin_camera import command, decide
from spin_run import Engine
from spin_stop import PATH


def record(n, folder):
    model = dict(np.load(PATH))
    rig = Engine(model)
    try:
        r, d = rig.run(
            cases(1, 87152, True)[0],
            n,
            "camera",
            "clear",
            87152,
            save_frames=False,
            early=True,
        )
    finally:
        rig.close()
    if not r["passed"]:
        print(r)
        raise RuntimeError("The uninterrupted run failed")
    r.update(
        model_sha256=hashlib.sha256(PATH.read_bytes()).hexdigest(),
        qpos_interval_ms=10,
        commands_sha256=hashlib.sha256(d["ctrl"].tobytes()).hexdigest(),
    )
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "endurance.json").write_text(json.dumps(r, indent=2) + "\n")
    keep = (
        "features",
        "action",
        "accepted",
        "predicted",
        "stats",
        "row",
        "decisions_ms",
        "exposure_ms",
        "ids",
        "raw_metric",
    )
    np.savez_compressed(
        folder / "endurance.npz",
        **{k: d[k] for k in keep},
        qpos=d["qpos"][::10],
        dt=0.01,
        winding=d["winding"][::10],
        projection=d["projection"][::10],
    )
    print(n, r["net_turns"], r["hold_span_mm"], r["min_projection"], flush=True)


def verify(folder=DIR):
    """Recompute every motor command using only the recorded image features and run all 1 ms steps."""
    from mujoco.rollout import Rollout

    with np.load(folder / "endurance.npz") as f:
        z = dict(f)
    r = json.loads((folder / "endurance.json").read_text())
    assert (
        r["passed"]
        and r["model_sha256"] == hashlib.sha256(PATH.read_bytes()).hexdigest()
    )
    net = dict(np.load(PATH))
    sequence = [net["pre"], net["entry"]]
    count = r["goal"]
    for j, pixels in enumerate(z["features"]):
        key = "brake" if j + 1 == count else "steer"
        which, ok, pred = decide(net, pixels, "camera", key)
        np.testing.assert_array_equal(pred, z["predicted"][j])
        np.testing.assert_array_equal(ok, z["accepted"][j])
        assert which == z["action"][j]
        sequence.append(command(net, key, which, pred))
    drive = np.vstack(sequence).repeat(2, axis=0)
    assert len(drive) == SETTLE + PERIOD * count + HOLD
    assert hashlib.sha256(drive.tobytes()).hexdigest() == r["commands_sha256"]
    lab = Engine(net, False)
    initial = lab.start(z["row"])
    with Rollout() as roll:
        s, _ = roll.rollout(
            lab.m, initial, np.r_[0.0, z["qpos"][0], np.zeros(28)], drive
        )
    q = np.vstack([z["qpos"][0], s[0, :, 1:30]])
    np.testing.assert_array_equal(q[::10], z["qpos"])
    _a, c, phi, rad = components(q)
    angle = np.unwrap(phi) / (2 * np.pi)
    np.testing.assert_array_equal(angle[::10], z["winding"])
    assert (
        np.max(abs(angle[z["decisions_ms"]] - angle[0] - np.arange(1, count + 1)))
        < 0.125
    )
    assert (
        np.linalg.norm(np.ptp(c[-501:], axis=0)) < 0.002
        and abs(angle[-1] - angle[0] - count) < 0.06
    )
    assert np.ptp(angle[-501:]) * 360 < 7.0 and rad.min() > 0.08
    print(count, "turns, identical controls and full physics replay", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=DIR)
    ap.add_argument("--verify", action="store_true")
    opt = ap.parse_args()
    if not opt.verify:
        record(opt.n, opt.out)
    verify(opt.out)
