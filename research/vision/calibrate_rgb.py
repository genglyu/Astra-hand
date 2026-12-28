"""Select post-calibration on 108 paired development scenes only.

No desk sample or closed-loop validation record is loaded by this script.
The frozen sensor network, its predictions, and the actions stay unchanged.
"""

import json
from collections import defaultdict

import numpy as np
from calibrated import PARAMETERS, WEIGHTS, bucket
from observer import LEADS, STEP, STEPS, TIME, permission, replay
from pen_protocol import checksum
from rgb_development import OUT, SEED, layout, manifest

CLOCK = TIME * STEP


def development():
    protocol = json.loads((OUT / "protocol.json").read_text())
    assert protocol == manifest()
    rows = [
        json.loads(line) for line in (OUT / "results.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 216
    data = defaultdict(list)
    for i, c, sign, mode in layout():
        with np.load(OUT / f"{i:04d}.npz") as z:
            r = json.loads(str(z["meta"]))
            assert rows[i] == r and r["mode"] == mode and r["sign"] == sign
            assert r["pair"] == c["pair"] and r["group"] == c["group"]
            assert len(z["q"]) == 3
            for k in ("q", "u", "px", "repeat", "pose", "near", "success"):
                data[k].append(z[k])
    return {k: np.concatenate(v) for k, v in data.items()}


def first_approval(prediction, success):
    """Reward each first correct local call, charge 24 per local false call."""
    best = -np.inf
    success = success.reshape(-1, 3)
    for t in range(500, 1001, 2):
        mask = prediction["eligible"] & (prediction["score"] >= t / 1000)
        calls = mask.reshape(-1, 3)
        first = calls & (calls.cumsum(1) == 1)
        right = np.sum(first & success)
        wrong = np.sum(first & ~success)
        utility = right - 24 * wrong
        if utility >= best:
            best = utility
            entry = {"threshold": t / 1000, "correct": int(right), "false": int(wrong)}
    return entry


def ratio(prediction, d, mask, j, target):
    a = prediction["pose"][..., j, :]
    b = d["pose"][:, target.clip(0, STEPS - 1)]
    distance = np.linalg.norm(a[..., :3] - b[..., :3], axis=-1)
    dot = (a[..., 3:] * b[..., 3:]).sum(-1)
    angle = np.rad2deg(np.arccos(dot.clip(-1, 1)))
    err = np.stack([distance, angle], axis=-1)[mask]
    score = err / prediction["width"][..., j, :][mask]
    # Keep all repeated observations, but every represented scene has total weight one.
    scene = np.where(mask)[0] // 6
    unique, index, count = np.unique(scene, return_inverse=True, return_counts=True)
    if len(unique) < 10:
        return None, len(unique)
    quantile = np.quantile(
        score, 0.90, axis=0, method="inverted_cdf", weights=1.0 / count[index]
    )
    return quantile, len(unique)


def estimate(d, model):
    y = replay(model, d["q"], d["u"], d["px"], d["repeat"])
    table = np.zeros((2, 3, len(LEADS), 2))
    sizes = np.zeros(table.shape[:-1], int)
    for j, h in enumerate(LEADS):
        k = TIME + h // STEP - 1
        near = d["near"][:, k.clip(0, STEPS - 1)]
        for phase, (lo, hi) in enumerate(((240, 2640), (2640, 3360))):
            use = (CLOCK >= lo) & (CLOCK + h <= hi) & near
            for age in range(3):
                mask = use & (bucket(y["age"]) == age)
                q, sizes[phase, age, j] = ratio(y, d, mask, j, k)
                # Insufficient support in this age bin: pool all exposures
                # within this phase. Report all bin counts to make it visible.
                if q is None:
                    q, _ = ratio(y, d, use, j, k)
                    if q is None:
                        raise ValueError("Insufficient coverage for an entire phase")
                table[phase, age, j] = q
    p = permission(model, y, d["q"], d["u"])
    return dict(
        seed=SEED,
        scenes=len(d["q"]) // 6,
        placements=len(d["q"]) // 3,
        observer_sha256=checksum(WEIGHTS),
        protocol_sha256=checksum(OUT / "protocol.json"),
        gain=table.tolist(),
        eligible_scenes=sizes.tolist(),
        **first_approval(p, d["success"][:, -1]),
    )


if __name__ == "__main__":
    value = estimate(development(), dict(np.load(WEIGHTS)))
    PARAMETERS.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    print(value)
