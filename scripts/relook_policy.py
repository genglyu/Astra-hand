"""Paired practice. Only a small tree interpreter and the saved numbers are needed at inference."""

import argparse
import json
from pathlib import Path

import numpy as np

TASKS = ("sticks", "apple", "ball")
THRESHOLDS = (
    -2.0,
    -0.15,
    -0.05,
    0.0,
    0.025,
    0.05,
    0.1,
    0.15,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
    2.0,
)


def forest(x, y, *, trees=24, depth=6, leaf=6, seed=400):
    from sklearn.ensemble import ExtraTreesRegressor

    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=float)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("invalid development data")
    f = ExtraTreesRegressor(
        n_estimators=trees, max_depth=depth, min_samples_leaf=leaf, random_state=seed
    ).fit(x, y)
    out = []
    for t in f.estimators_:
        a = t.tree_
        nodes = []
        for i, j in enumerate(a.feature):
            # A preorder tree has its left child immediately after the split.
            if j >= 0:
                assert a.children_left[i] == i + 1
                nodes.append([int(j), float(a.threshold[i]), int(a.children_right[i])])
            else:
                nodes.append([-1, *np.round(a.value[i, :, 0], 6).tolist()])
        out.append(nodes)
    model = {"width": x.shape[1], "forest": out}
    np.testing.assert_allclose(
        infer(model, x[:24]), f.predict(x[:24]).reshape(min(len(x), 24), -1), atol=6e-7
    )
    return model


def infer(model, x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 2:
        return np.stack([infer(model, r) for r in x])
    if x.shape != (model["width"],) or not np.isfinite(x).all():
        raise ValueError("observation missing or wrong size")
    total = None
    for nodes in model["forest"]:
        i = 0
        while True:
            a = nodes[i]
            if a[0] < 0:
                break
            i = i + 1 if float(x[a[0]]) <= a[1] else a[2]
        if total is None:
            total = np.array(a[1:])
        else:
            total += a[1:]
    return total / len(model["forest"])


def ask(policy, x):
    # Calibration may collapse the decision to a fixed rule. These two
    # endpoints do not require the original observation classifier at runtime.
    if abs(policy["threshold"]) == 2:
        return policy["threshold"] < 0
    return bool(infer(policy["gate"], x)[0] > policy["threshold"])


def act(policy, x, image):
    if image is None:
        v = infer(policy["local"], x)
    else:
        v = infer(policy["sighted"], image[:2])
    if "work_cost" in policy:
        v = v - np.array(policy["work_mean"]) * policy["work_cost"]
    return int(v.argmax())


def read(folder, kind, split):
    rows = [
        json.loads(l)
        for l in (folder / f"{kind}_{split}.jsonl").read_text().splitlines()
    ]
    source = "test" if split == "live" else split
    if kind == "sticks":
        from relook_sticks import SPLITS as sticks

        assert [r["id"] for r in rows] == list(range(sticks[source][0]))
        assert all(r["split"] == source for r in rows)
    else:
        from relook_rotation import cases

        assert [(kind, r["seed"], r["setting"]) for r in rows] == list(
            cases(kind, source)
        )
    if split != "live":
        if kind == "sticks":
            count = 2
        else:
            from relook_rotation import MOTIONS

            count = len(MOTIONS[kind])
        required = [str(i) for i in range(count)]
        if any(list(r["branches"]) != required for r in rows):
            raise ValueError(f"missing or reordered action in {kind} {split}")
    return rows


def fit(folder, kind):
    from sklearn.model_selection import KFold

    rows = read(folder, kind, "train")
    x = np.array([r["local"] for r in rows])
    y = np.array([[int(b["passed"]) for b in r["branches"].values()] for r in rows])
    model = {
        "task": kind,
        "best_fixed": int(y.sum(0).argmax()) if kind != "sticks" else 0,
    }
    if kind == "sticks":
        # Both branches were physically evaluated. No in-sample policy labels.
        gain = y[:, 1] - y[:, 0]
    else:
        valid = np.array([r["image"] is not None for r in rows])
        features = np.array([(r["image"] or [0, 0])[:2] for r in rows])
        local_score = np.empty_like(y, dtype=float)
        seen_score = local_score.copy()
        for train, test in KFold(5, shuffle=True, random_state=484).split(x):
            ok = train[valid[train]]
            local_score[test] = infer(forest(x[train], y[train]), x[test])
            seen_score[test] = infer(forest(features[ok], y[ok]), features[test])
        idx = np.arange(len(y))
        gain = (y[idx, seen_score.argmax(1)] - y[idx, local_score.argmax(1)]) * valid
        model["local"] = forest(x, y)
        model["sighted"] = forest(features[valid], y[valid])
    model["gate"] = forest(x, gain, trees=20, depth=5, leaf=10)
    cal = read(folder, kind, "cal")

    def evaluate(t):
        model["threshold"] = t
        rec = [select(model, r, "policy") for r in cal]
        return {
            "threshold": t,
            "ok": sum(a["passed"] for a in rec),
            "frames": sum(a["look"] for a in rec),
            "violations": sum(a["violation"] for a in rec),
        }

    grid = [evaluate(t) for t in THRESHOLDS]
    best = max(
        grid, key=lambda a: (a["ok"], -a["violations"], -a["frames"], a["threshold"])
    )
    # A constant disposition is a valid outcome. Do not keep a needless gate or take a
    # reference frame if no query can ever be made. Keep both reviewers for ablations.
    model["threshold"] = best["threshold"]
    if best["frames"] == 0:
        model["threshold"] = 2.0
    elif best["frames"] == sum(
        r.get("first", r.get("status") == "eligible") for r in cal
    ):
        model["threshold"] = -2.0
    model["calibration"] = grid
    model["practice_gain"] = [int((gain == j).sum()) for j in (-1, 0, 1)]
    print(kind, best, model["threshold"], model["practice_gain"], flush=True)
    (folder / f"{kind}_policy.json").write_text(
        json.dumps(model, separators=(",", ":"), allow_nan=False) + "\n"
    )
    return model


def select(model, r, method):
    kind = model["task"]
    sticks = kind == "sticks"
    x = r["local"]
    photo = not sticks and (
        method == "always" or (method == "policy" and model["threshold"] < 2.0)
    )
    can = r["status"] == "eligible" if sticks else r["first"]
    look = can and (method == "always" or (method == "policy" and ask(model, x)))
    used = look and (r["branches"]["1"]["seen"] if sticks else r["image"] is not None)
    if method == "base":
        j = 0
    elif method == "fixed":
        j = model["best_fixed"]
    elif sticks:
        j = int(look)
    else:
        j = act(model, x, r["image"] if used else None)
    branch = r["branches"][str(j)]
    if sticks:
        stop = branch.get("stop", "done")
        violation = stop == "initial_contact" or not branch.get(
            "physical_limits_ok", True
        )
        # A failed pickup/toss/turn may have several causes. Its limits were not stored separately.
        unknown = stop in ("pickup", "toss", "turn", "first_grasp")
        photo = stop in ("block_view", "transfer", "done")
    else:
        stop = "done" if branch["passed"] else "rotation"
        violation = (
            branch["max_joint_speed_ratio"] > 1
            or branch["command_limit_violations"] > 0
            or branch["max_penetration_mm"] >= 1
            or branch["max_self_penetration_mm"] >= 1
        )
        unknown = False
    return {
        "task": kind,
        "case": r.get("seed", r.get("id")),
        "setting": r.get("setting", "mat"),
        "method": method,
        "other_frame": int(photo),
        "look": int(look),
        "used": int(used),
        "action": j,
        "passed": int(branch["passed"]),
        "stop": stop,
        "violation": int(violation),
        "limits_unknown": int(unknown),
        "ms": branch.get("ms", ""),
        "work": branch.get("work", ""),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    for k in TASKS:
        fit(a.folder, k)
