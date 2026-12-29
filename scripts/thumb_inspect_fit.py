"""Causal policy selection on matched prefixes. Labels never enter deployed features."""

import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from thumb_inspect_data import PROBES, SHIFTS, TEST, TRAIN
from thumb_timing_data import write_csv


def predict(x, y, train, test, linear=False):
    model = (
        make_pipeline(StandardScaler(), Ridge(alpha=8))
        if linear
        else DecisionTreeRegressor(max_depth=3, min_samples_leaf=20, random_state=17)
    )
    return model.fit(x[train], y[train]).predict(x[test])


def crossfit(x, y, linear=False):
    out = np.empty(y.shape, float)
    for train, test in KFold(4, shuffle=True, random_state=11).split(x[:TRAIN]):
        out[test] = predict(x, y, train, test, linear)
    out[TRAIN:] = predict(x, y, slice(None, TRAIN), slice(TRAIN, None), linear)
    return out


def evaluate(folder):
    data = np.load(folder / "local.npz")
    images = np.load(folder / "vision.npy")
    assert np.isfinite(images).all()
    images[:, :, 2] = (images[:, :, 2] + 90) % 180 - 90
    scores = data["scores"]
    y = data["truth"][:, :, 1] * 1000
    # t=19. The selector can schedule zero, one (90 ms), or two exposures.
    early = data["pre"][:, 0]
    slots = []
    for p in range(3):
        for frames in range(3):
            x = data["post"][:, p]
            if frames:
                x = np.c_[x, images[:, 1 + p]]
            if frames == 2:
                x = np.c_[x, images[:, 0]]
            # 109 ms sensor evidence for a decision at 110 ms.
            for local in (False, True):
                est = crossfit(x, y[:, p], True)
                inputs = np.c_[est, x[:, :4]] if local else x
                a = crossfit(inputs, scores[:, p, :, 0]).argmax(1)
                result = scores[np.arange(len(a)), p, a, 0]
                slots.append((p, frames, local, a, result, est))
    rows = []
    for policy in ("A", "B", "C", "D", "E", "E2"):
        options = [
            s
            for s in slots
            if (policy not in ("A", "C") or s[0] == 0)
            and (policy not in ("A", "B") or s[1] == 0)
            and (policy != "E2" or s[1] == 2)
            and s[2] == policy.startswith("E")
        ]
        gain = np.column_stack([s[4] - 0.03 * s[1] for s in options])
        value = predict(early, gain, slice(None, TRAIN), slice(TRAIN, None)).reshape(
            TEST, -1
        )
        for i, j in enumerate(value.argmax(1), TRAIN):
            p, f, local, a, r, est = options[j]
            rows.append(
                {
                    "seed": 5100000 + i,
                    "policy": policy,
                    "probe_mrad": PROBES[p],
                    "frames": f,
                    "shift_urad": SHIFTS[a[i]],
                    "passed": r[i],
                    "safe": scores[i, p, a[i], 1],
                    "possible": scores[i, :, :, 0].max(),
                    "possible_probe": scores[i, p, :, 0].max(),
                    "y_mm": round(y[i, p], 6),
                    "estimate_mm": round(est[i], 6) if local else "",
                }
            )
    return rows


if __name__ == "__main__":
    rows = evaluate(Path(sys.argv[1]))
    write_csv(Path(sys.argv[2]) / "local.csv", rows)
    from collections import Counter

    for k in dict.fromkeys(r["policy"] for r in rows):
        z = [r for r in rows if r["policy"] == k]
        print(
            k,
            *[
                sum(r[f] for r in z)
                for f in ("passed", "safe", "frames", "possible", "possible_probe")
            ],
            Counter(r["probe_mrad"] for r in z),
            Counter(r["frames"] for r in z),
        )
