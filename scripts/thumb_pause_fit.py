"""Learn a review policy and then learn the value of waiting in a pinch on separate seeds."""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.tree import DecisionTreeRegressor
from thumb_pause_data import SHIFTS, cases, write_csv

REPORT = Path(__file__).resolve().parents[1] / "reports/pen/thumb_pause"
COST = 0.00012


def load(folder, split, sub):
    tag = f"{split}_{sub}"
    r = np.genfromtxt(
        folder / f"{tag}.csv", delimiter=",", names=True, dtype=None, encoding="utf8"
    ).reshape(-1, 2, 3)
    expected = np.array(list(cases(split, sub)), dtype=object)
    for j, key in enumerate(("seed", "group", "mode", "sub", "delay", "eta")):
        assert np.all(r[key] == expected[:, j, None, None])
    assert np.all(r["hold"] == np.array([[0], [1]])) and np.all(r["shift"] == SHIFTS)
    with np.load(folder / f"{tag}.npz") as a:
        x = a["early"]
        pixels = a["rgb"]
    np.testing.assert_array_equal(x[:, 0], r["eta"][:, 0, 0])
    assert len(x) == len(pixels) == len(r)
    return r, x, pixels


def fit(x, y, depth, leaf):
    model = DecisionTreeRegressor(
        max_depth=depth, min_samples_leaf=leaf, random_state=644
    ).fit(x, y)
    t = model.tree_
    nodes = np.c_[
        t.children_left, t.children_right, t.feature, t.threshold, t.value[:, :, 0]
    ].tolist()
    np.testing.assert_allclose(
        [infer(nodes, v) for v in x], model.predict(x).reshape(len(x), -1)
    )
    return nodes


def infer(nodes, x):
    x = np.asarray(x, np.float32)
    if not np.isfinite(x).all():
        raise ValueError("missing observation")
    node = nodes[0]
    while node[2] >= 0:
        node = nodes[int(node[int(float(x[int(node[2])]) > node[3])])]
    return node[4:]


def frame(pixels):
    x, y, ang, size = pixels
    return np.array([x, y, (ang + 90) % 180 - 90, size])


def advise(model, hold, pixels):
    return int(np.argmax(infer(model["review"][int(hold)], frame(pixels))))


def gate(model, local, key="full"):
    if key == "eta":
        local = local[:1]
    if key == "touch":
        local = local[1:]
    return int(infer(model[key], local)[0] > 0)


def selected(model, pixels):
    return np.array([[advise(model, b, p[b]) for b in (0, 1)] for p in pixels])


def train(folder, sub):
    steps = (1, 2) if sub == "shared" else (sub,)

    # Pool within partitions so both resolutions of a seed stay together.
    def join(blocks):
        halves = [np.split(b, 2) for b in blocks]
        return np.concatenate([h[i] for i in (0, 1) for h in halves])

    r, x, pixels = map(join, zip(*(load(folder, "train", b) for b in steps)))
    cut = len(x) // 2
    # No gate example contributed labels to the reviewer.
    model = {
        "review": [
            fit(
                np.array([frame(p) for p in pixels[:cut, b]]),
                r["ok"][:cut, b],
                3,
                18 * len(steps),
            )
            for b in (0, 1)
        ]
    }
    model["blind"] = r["ok"][:cut].sum(0).argmax(axis=1).tolist()
    pick = selected(model, pixels[cut:])
    rewards = r["ok"][cut:] - COST * r["launch"][cut:]
    delta = np.diff(
        np.take_along_axis(rewards, pick[:, :, None], 2)[:, :, 0], axis=1
    ).ravel()
    for key, col in [
        ("full", slice(None)),
        ("eta", slice(1)),
        ("touch", slice(1, None)),
    ]:
        model[key] = fit(x[cut:, col], delta, 2, 24 * len(steps))
    return model


def compare(folder, model, split, sub):
    r, x, pixels = load(folder, split, sub)
    pick = selected(model, pixels)
    results = []
    summary = []
    for name in (
        "direct",
        "pinch",
        "fixed90",
        "eta",
        "touch",
        "full",
        "blind",
        "no_review",
    ):
        if name in ("direct", "pinch"):
            b = np.full(len(x), int(name == "pinch"))
        elif name == "fixed90":
            b = (x[:, 0] > 90).astype(int)
        else:
            b = np.array(
                [
                    gate(model, v, "full" if name in ("blind", "no_review") else name)
                    for v in x
                ]
            )
        a = pick[np.arange(len(x)), b] if name != "no_review" else np.zeros(len(x), int)
        if name == "blind":
            a = np.array(model["blind"])[b]
        z = r[np.arange(len(x)), b, a]
        for i, row in enumerate(z):
            results.append(
                dict(
                    split=split,
                    policy=name,
                    **{
                        k: row[k]
                        for k in (
                            "sub",
                            "seed",
                            "delay",
                            "hold",
                            "shift",
                            "launch",
                            "clamped",
                            "contact_ok",
                            "restored",
                            "ready",
                            "passed",
                            "ok",
                        )
                    },
                )
            )
        for ms in [0] if split == "shared" else [0, *np.unique(z["delay"])]:
            block = z if not ms else z[z["delay"] == ms]
            summary.append(
                dict(
                    split=split,
                    policy=name,
                    sub=sub,
                    delay=ms,
                    n=len(block),
                    **{
                        k: int(block[k].sum())
                        for k in (
                            "hold",
                            "clamped",
                            "contact_ok",
                            "restored",
                            "ready",
                            "passed",
                            "ok",
                        )
                    },
                    launch_mean=round(block["launch"].mean(), 2),
                )
            )
    return results, summary


def report(folder):
    policies = {str(sub): train(folder, sub) for sub in (1, 2)}
    rows = []
    summary = []
    for split in ("test", "extra"):
        for key, model in policies.items():
            r, s = compare(folder, model, split, int(key))
            rows.extend(r)
            summary.extend(s)
    policies["shared"] = train(folder, "shared")
    for sub in (1, 2):
        r, s = compare(folder, policies["shared"], "shared", sub)
        rows.extend(r)
        summary.extend(s)
    return policies, rows, summary


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    model, rows, summary = report(folder)
    (folder / "policy.json").write_text(json.dumps(model, indent=1) + "\n")
    write_csv(folder / "decisions.csv", rows)
    write_csv(folder / "summary.csv", summary)
