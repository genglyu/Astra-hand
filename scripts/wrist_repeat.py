"""Repeat three empty-hand poses to separate random jitter from common bias.

The camera fit sees only hand silhouettes. The withheld target is the static
coin from the raised-table scan, photographed with the same optical shift.
"""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from magic_model import OUT
from magic_vision import palm_pose
from nail_coin_model import model
from nail_scan import RAISE
from nail_vision import LOOK
from t800_trial import HAND
from wrist_align import (
    NAME,
    ContourFit,
    booth,
    capture,
    external,
    poses,
    quality,
    tests,
)
from wrist_preflight import load
from wrist_sensor import Reader

PATH = OUT / "wrist_repeat.npz"
COUNT = 9
SEED = 61190


def average(frames):
    batch = np.asarray(frames)
    if batch.shape != (COUNT, 3, 400, 640, 3) or batch.dtype != np.uint8:
        raise ValueError("Require nine sets of three 640 x 400 RGB images")
    for j in range(3):
        if any(
            np.array_equal(batch[i, j], batch[k, j])
            for i in range(COUNT)
            for k in range(i)
        ):
            raise ValueError("Identical frames are not independent pose repetitions")
    return np.median(batch, axis=0).astype(np.uint8)


def variations():
    q = poses()
    rng = np.random.default_rng(SEED)
    first = np.random.default_rng(671)
    for key, shift, sd in tests():
        if sd == 0:
            continue
        noise = first.normal(0, sd, (3, len(HAND)))
        for group in ("independent", "bias"):
            command = np.broadcast_to(q, (COUNT, *q.shape)).copy()
            if group == "independent":
                diff = np.concatenate(
                    [noise[None], rng.normal(0, sd, (COUNT - 1, 3, len(HAND)))]
                )
            else:
                # Same signed error on each joint in all poses and all takes.
                diff = rng.normal(0, sd, (1, 1, len(HAND))) + rng.normal(
                    0, 0.001, (COUNT, 3, len(HAND))
                )
            command[:, :, HAND] += diff
            yield key, group, shift, command


def replay(original, saved=None):
    with np.load(OUT / "scanpick.npz") as z:
        q_coin = z["qpos"][np.asarray(LOOK) * 4]
    m = model(True, surface_mm=RAISE)
    fk = [palm_pose(m, q[:58]) for q in q_coin]
    truth = q_coin[0, 58:61] - [0.0, 0.0, 0.00105]
    q = poses()
    output = {}
    rows = []
    fit = ContourFit(original["reference"])
    reader = Reader(booth()) if saved is None else None
    try:
        for key, group, offset, command in variations():
            name = key + "_" + group
            if reader is not None:
                frames = np.stack([capture(reader, v, offset) for v in command])
            else:
                frames = saved[name]
            output[name] = frames
            if group == "independent":
                np.testing.assert_array_equal(frames[0], original[key])
            row = {"case": key, "group": group, "offset": offset.tolist()}
            for label, batch in (("one", frames[0]), ("median", average(frames))):

                def render(x, i, name=name, label=label):
                    tag = f"{name}_{label}_{i}"
                    if saved is not None:
                        np.testing.assert_allclose(
                            x, saved[tag + "_x"], rtol=0, atol=1e-10
                        )
                        return saved[tag]
                    output[tag + "_x"] = x.copy()
                    output[tag] = (
                        capture(reader, q[:2], x)
                        if i < 2
                        else capture(reader, q[2:], x)[0]
                    )
                    return output[tag]

                try:
                    estimate, err = fit.solve(batch, render)
                except ValueError as exc:
                    row[label] = {"accepted": False, "reason": str(exc)}
                else:
                    test = quality(original[key + "_rgb"], fk, truth, estimate)
                    row[label] = {
                        **test,
                        "estimate": estimate.tolist(),
                        "validation": err,
                    }
                print(
                    key,
                    group,
                    label,
                    row[label].get("norm_mm", row[label].get("reason")),
                    flush=True,
                )
            rows.append(row)
    finally:
        if reader is not None:
            reader.close()
    summary = {}
    for group in ("independent", "bias"):
        for label in ("one", "median"):
            subset = [x[label] for x in rows if x["group"] == group]
            accepted = [r for r in subset if r["accepted"]]
            err = [r["norm_mm"] for r in accepted]
            summary[group + "_" + label] = {
                "total": len(subset),
                "accepted": len(accepted),
                "median_mm": float(np.median(err)) if err else None,
                "max_mm": max(err, default=None),
                "max_height_mm": max(
                    (abs(r["height_mm"]) for r in accepted), default=None
                ),
            }
    base = json.loads((OUT / (NAME + ".json")).read_text())["stats"]["encoder"]["after"]
    assert summary["independent_one"]["accepted"] == base["accepted"]
    assert summary["independent_one"]["max_mm"] == base["max_3d_mm"]
    return {
        "origin": "simulation",
        "repeats": COUNT,
        "seed": SEED,
        "summary": summary,
        "trials": rows,
    }, output


def record(check=False):
    with (
        np.load(OUT / (NAME + ".npz")) as original,
        np.load(PATH) if check else nullcontext() as saved,
    ):
        report, output = replay(original, saved)
    if check:
        assert report == json.loads(PATH.with_suffix(".json").read_text())
    else:
        np.savez_compressed(PATH, **output)
        PATH.with_suffix(".json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
    print(report["summary"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--current",
        type=Path,
        help="Folder containing 01_open.png to 09_pinch.png, original mount with nails only",
    )
    group.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.current:
        batch = [
            load(
                [
                    args.current / f"{i:02d}_{tag}.png"
                    for tag in ("open", "closed", "pinch")
                ]
            )
            for i in range(1, COUNT + 1)
        ]
        external(average(batch))
    else:
        record(args.check)
