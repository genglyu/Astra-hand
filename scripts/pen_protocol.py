"""Independent paired pen test manifest, specified before test-time rollouts."""

import argparse
import hashlib
import json

import numpy as np
from pen_lab import BASE, FRAC, grasp
from pen_policy import ENC_TIMES, FRAME_TIMES, GATES

SEED = 97183022
GROUPS = {"opposite": 100, "mixed": 100, "stress": 48, "in_grip": 64}
TEST = BASE / "test"


def dump(dst, obj):
    dst.write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cases(seed=SEED, groups=None):
    rng = np.random.default_rng(seed)
    rows = []
    for group, count in (GROUPS if groups is None else groups).items():
        for i in range(count):
            amp = 1.0
            if group == "opposite" or (group == "in_grip" and i < count // 2):
                z = [14.0, 14.0, 0.70, FRAC]
            elif group == "stress":
                z = [
                    rng.uniform(8.0, 22.0),
                    rng.uniform(1.0, 18.0),
                    rng.uniform(0.35, 1.05),
                    rng.uniform(0.322, 0.45),
                ]
                amp = 1.5
            else:
                z = [
                    rng.uniform(10.5, 17.5),
                    rng.uniform(1.0, 15.7),
                    rng.uniform(0.52, 0.88),
                    rng.uniform(0.282, 0.333),
                ]
            x = grasp(rng, 3, amp)
            duration = (
                2 * rng.integers(32, 53, 3) if group == "in_grip" else np.zeros(3, int)
            )
            seeds = rng.integers(1, 2**31 - 1, size=3)
            rows.append(
                {
                    "group": group,
                    "pair": i,
                    "z": z,
                    "x": x.tolist(),
                    "pre_ms": duration.tolist(),
                    "seeds": seeds.tolist(),
                }
            )
    return rows


def protocol(seed=SEED, groups=None):
    return {
        "seed": seed,
        "units": ["g", "mm", "sliding friction", "ballast mass fraction"],
        "assignment": "For each row test both signs of z[1]. Identical external mesh, colour, starting qpos and qvel, noise seed and protocol. Never select samples based on outcome.",
        "horizon": "All three attempts are scored. External replacement at the next random pre-grasp between attempts. Feedback only from earlier trials on the same pen. No score, contact or ground truth to the edge.",
        "pre_ms": "Optional immediate closure with one constant motor target. Part of the scored attempt, before the policy takes over. Any absence of contact at takeover fails the trial.",
        "conditions": [
            "adaptive",
            "reset on every attempt",
            "opposite first history on attempt two",
        ],
        "extra": "On the first 24 pairs each of opposite and mixed, also measure partial occlusion, blur, and zero residual on turns 2-5.",
        "timing": {
            "dt_ms": 1,
            "command_ms": 2,
            "camera_timestamps_ms": FRAME_TIMES.tolist(),
            "encoders_ms": ENC_TIMES.tolist(),
            "blocks_ms": GATES.tolist(),
            "delay_ms": 20,
        },
        "five": "Five successive 480 ms revolutions. Both per-period and cumulative absolute error < 1/8 turn. Min projection > 0.08, each mean > 0.29, >90% supported. No speed or command limit violation. Depth < 1.3 mm throughout the five turns and acquisition.",
        "success": "Five plus a 720 ms stop. Net error < 0.06 turn, final 500 ms COM range < 2 mm, angular drift < 7 degrees, >95% supported. Motion and command limits also hold through braking.",
        "cases": cases(seed, groups),
    }


def save(folder=TEST):
    path = folder / "protocol.json"
    folder.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert json.loads(path.read_text()) == protocol()
    else:
        dump(path, protocol())
    print(path, checksum(path))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.parse_args()
    save()
