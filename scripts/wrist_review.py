"""Inspect a time-stamped RGB recording of the coin drop, entirely offline.

Requires only NumPy, SciPy and Pillow. There are no simulator, camera driver
or robot imports. An observation of a disk never certifies contact or force.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from wrist_coin import locate, phase
from wrist_contour import compare
from wrist_profile import LOW, SIZE, P

TIMES = (1020, 1160, 2940, 3000, 3280, 3340)
DEADLINES = (1200, 1200, 3040, 3040, 3420, 3420)
MOUNTS = {"low": LOW, "original": P}
GOALS = ("pinch", "palm", "palm")
SCHEMA = "wave-wrist-v1"


def clock(rows):
    if not isinstance(rows, list) or len(rows) != len(TIMES):
        return "require six exposure records"
    prev = (-1, -1.0, -1.0)
    for row, t, limit in zip(rows, TIMES, DEADLINES, strict=True):
        if not isinstance(row, dict):
            return "invalid exposure record"
        vals = [row.get(k) for k in ("seq", "capture_ms", "ready_ms")]
        if type(vals[0]) is not int or any(
            type(x) not in (int, float) or not np.isfinite(float(x)) for x in vals
        ):
            return "invalid sequence or time"
        if any(a <= b for a, b in zip(vals, prev, strict=True)):
            return "repeated or out-of-order input"
        idx, a, b = vals
        if abs(a - t) > 18.0 or not a <= b <= min(a + 40.0, limit):
            return "out of window or late"
        prev = idx, a, b
    return None


def pair(a, b, target):
    if a["phase"] != target or b["phase"] != target:
        return False
    return bool(np.linalg.norm(np.subtract(a["center_mm"], b["center_mm"])) < 1.0)


def detect(im, origin):
    item = locate(im, origin=origin)
    label = phase(item)
    # Added conservative check for a rim seen nearly edge-on at rest.
    # Do not apply the resting orientation prior to a pinched or flying coin.
    if label == "palm" and (
        item["worst_px"] > 1.25 or item["rms_px"] > 0.28 or item["normal"][0] < 0.98
    ):
        return {
            "phase": "unknown",
            "reason": "resting outline uncertain",
            "accepted": False,
        }
    if label == "unknown":
        return {
            "phase": "unknown",
            "reason": item.get("reason", "unresolved"),
            "accepted": False,
        }
    return {"phase": label, **item}


def inspect(metadata, reference, current, frames):
    """Trace the optical evidence, never issuing actuation decisions."""
    base = {"scope": "offline RGB evidence only", "verified": False}
    if not isinstance(metadata, dict) or metadata.get("schema") != SCHEMA:
        return {**base, "reason": "unknown recording format"}
    mount = metadata.get("mount")
    if not isinstance(mount, str) or mount not in MOUNTS:
        return {**base, "reason": "unknown calibration"}
    fault = clock(metadata.get("frames"))
    if fault:
        return {**base, "reason": fault}
    if len(reference) != 2 or len(current) != 2 or len(frames) != 6:
        return {**base, "reason": "incomplete image set"}
    images = [*reference, *current, *frames]
    if any(
        img.shape != (SIZE[1], SIZE[0], 3) or img.dtype != np.uint8 for img in images
    ):
        return {**base, "reason": "wrong image format"}
    # A literal copy of both reference images does not demonstrate freshness.
    if any(
        np.array_equal(ref, now) for ref, now in zip(reference, current, strict=True)
    ):
        return {**base, "reason": "copied alignment frame"}
    alignment = compare(reference, current)
    if not alignment["aligned"]:
        return {**base, "reason": "alignment mismatch", "alignment": alignment}
    if any(
        np.array_equal(img, prev) for j, img in enumerate(frames) for prev in frames[:j]
    ):
        return {**base, "reason": "repeated image"}
    evidence = [detect(im, MOUNTS[mount]) for im in frames]
    pairs = [
        pair(evidence[i], evidence[i + 1], goal)
        for i, goal in zip((0, 2, 4), GOALS, strict=True)
    ]
    # With the original bracket, a missed early palm observation can lead to
    # a two-joint adjustment. We still need two fresh late observations.
    ok = bool(pairs[0] and pairs[-1] and (mount == "original" or pairs[1]))
    return {
        **base,
        "verified": ok,
        "reason": "consistent views" if ok else "unconfirmed phase",
        "mount": mount,
        "alignment": alignment,
        "pairs": pairs,
        "observations": evidence,
    }


def image(folder, name):
    with Image.open(folder / (name + ".png")) as f:
        if f.format != "PNG" or f.mode != "RGB" or f.size != SIZE:
            raise ValueError("Expected unscaled 640 x 400 RGB PNG images")
        return np.array(f)


def read(folder):
    meta = json.loads((folder / "record.json").read_text(encoding="utf-8"))
    calibration = [
        [image(folder, prefix + "_" + pose) for pose in ("open", "closed")]
        for prefix in ("ref", "now")
    ]
    return inspect(meta, *calibration, [image(folder, str(t)) for t in TIMES])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    try:
        report = read(args.folder)
    except (ValueError, OSError, OverflowError, Image.DecompressionBombError) as e:
        report = {"verified": False, "reason": str(e)}
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["verified"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
