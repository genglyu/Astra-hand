"""Learn catch choices, then work backwards through the remaining exposure opportunities."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeRegressor
from thumb_attention_stats import read
from thumb_timing import ACTIONS, DECISION, TIMES, history, image_input, look, pick
from thumb_timing_data import cases


def data(folder, split):
    frames = read(folder / "frames.csv")
    assert [
        (r["group"], int(r["seed"]), int(r["substeps"]), r["mode"]) for r in frames
    ] == list(cases(split))
    np.testing.assert_array_equal(
        np.load(folder / "snapshots.npy"), np.load(folder / "alt.npy")
    )
    rows = {}
    for r in read(folder / "base.csv") + read(folder / "alternatives.csv"):
        key = (r["seed"], int(r["action"]))
        assert key not in rows
        assert int(r["passed"]) == all(
            int(r[k]) for k in ("safe", "stable", "solo", "turn")
        )
        rows[key] = r
    y = np.array([[int(rows[r["seed"], a]["passed"]) for a in ACTIONS] for r in frames])
    q = np.load(folder / "encoder.npy")
    enc = [history(q, t) for t in (*TIMES, DECISION)]
    rgb = [
        image_input(
            [
                [r[k + str(t)] or np.nan for k in ("x", "y", "ax", "size")]
                for r in frames
            ]
        )
        for t in TIMES
    ]
    return frames, rows, y, enc, rgb


def pack(tree):
    t = tree.tree_
    return np.column_stack(
        (t.feature, t.threshold, t.children_left, t.children_right, t.value[:, :, 0])
    )


def fit_choices(enc, rgb, y, n, vision_only, leaf):
    m = {"vision_only": np.array(vision_only)}
    a = np.zeros((len(y), len(TIMES) + 1), dtype=int)
    labels = y - y.mean(axis=1, keepdims=True)
    for slot in range(-1, len(TIMES)):
        x = (
            enc[-1]
            if slot == -1
            else (rgb[slot] if vision_only else np.column_stack((rgb[slot], enc[-1])))
        )
        # Every training label for the scheduler uses a held-out catch prediction.
        folds = list(KFold(4, shuffle=True, random_state=324).split(x[:n]))
        for fit, test in [*folds, (np.arange(n), np.arange(n, len(y)))]:
            model = ExtraTreesRegressor(
                n_estimators=24,
                max_depth=7,
                min_samples_leaf=leaf,
                random_state=147 + slot,
                n_jobs=1,
            ).fit(x[fit], labels[fit])
            a[test, slot] = model.predict(x[test]).argmax(axis=1)
        if slot >= 0:
            missing = rgb[slot][:, 0] == -999
            a[missing, slot] = a[missing, -1]
        bank = [pack(t) for t in model.estimators_]
        m[f"pick{slot}"] = np.vstack(bank)
        m[f"roots{slot}"] = np.cumsum([0] + [len(t) for t in bank[:-1]])
    return m, a


def schedule(enc, hit, n, cost, leaf, depth, slots=None):
    # Continue if the expected improvement from looking now does not pay for the frame.
    slot = np.full(len(hit), -1, dtype=int)
    m = {}
    for i in reversed(range(len(TIMES)) if slots is None else slots):
        wait = hit[np.arange(len(hit)), slot] - cost * (slot >= 0)
        advantage = hit[:, i] - cost - wait
        tree = DecisionTreeRegressor(
            random_state=795 + i, min_samples_leaf=leaf, max_depth=depth
        )
        tree.fit(enc[i][:n], advantage[:n])
        slot[tree.predict(enc[i]) > 0] = i
        m[f"gate{i}"] = pack(tree)
    return m, slot


def infer(m, enc, rgb):
    selections = []
    for j in range(len(enc[0])):
        slot = next((i for i in range(len(TIMES)) if look(m, i, enc[i][j])), -1)
        choices = [
            pick(
                m, i, enc[-1][j], rgb[i][j] if i >= 0 and rgb[i][j, 0] != -999 else None
            )
            for i in range(len(TIMES))
        ]
        choices.append(pick(m, -1, enc[-1][j]))
        selections.append((slot, choices))
    return selections


def fit(folder):
    _, _, y, enc, rgb = data(folder, "dev")
    n = 72 * 24
    print(
        "training/validation",
        n,
        len(y) - n,
        "fixed",
        y.sum(0),
        "oracle",
        y.max(axis=1).sum(),
        flush=True,
    )
    best = None
    for vision_only in (True, False):
        for leaf in (4, 16):
            m, a = fit_choices(enc, rgb, y, n, vision_only, leaf)
            hit = y[np.arange(len(y))[:, None], a]
            print(
                "held-out per time and blind",
                vision_only,
                leaf,
                hit[n:].sum(axis=0),
                flush=True,
            )
            fixed = int(hit[n:, :-1].sum(axis=0).argmax())
            for size in (48, 120, 240):
                for depth in (1, 2):
                    for cost in (0.005, 0.015, 0.03, 0.06, 0.1):
                        gates, slots = schedule(enc, hit, n, cost, size, depth)
                        passed = int(hit[np.arange(n, len(y)), slots[n:]].sum())
                        pictures = int((slots[n:] >= 0).sum())
                        score = (passed - 0.03 * pictures, passed, -pictures)
                        if best is None or score > best[0]:
                            best = (
                                score,
                                {**m, **gates, "fixed": np.array(fixed)},
                                a,
                                slots,
                                (vision_only, leaf, size, depth, cost),
                            )
    score, m, a, slots, config = best
    # Same selected hyperparameters, restricting the time policy to one opportunity.
    _, _, size, depth, cost = config
    hit = y[np.arange(len(y))[:, None], a]
    for i, t in enumerate(TIMES):
        gate, _ = schedule(enc, hit, n, cost, size, depth, [i])
        m[f"only{t}"] = gate[f"gate{i}"]
    # Additional sensitivity study. Unknown discrete uniform acquisition-to-use latency.
    availability = np.array([np.mean(np.arange(8, 29) + t <= DECISION) for t in TIMES])
    delayed = hit.astype(float)
    delayed[:, :-1] = hit[:, [-1]] + availability * (hit[:, :-1] - hit[:, [-1]])
    robust = None
    for size in (48, 120, 240):
        for depth in (1, 2):
            for cost in (0.005, 0.015, 0.03, 0.06, 0.1):
                tg, ts = schedule(enc, delayed, n, cost, size, depth)
                utility = (
                    delayed[np.arange(n, len(y)), ts[n:]].sum()
                    - 0.03 * (ts[n:] >= 0).sum()
                )
                if robust is None or robust[0] < utility:
                    robust = (utility, tg, ts, (size, depth, cost))
    print(
        "jitter validation",
        robust[0],
        robust[3],
        np.bincount(robust[2][n:] + 1, minlength=9),
    )
    m.update({"lag" + k: v for k, v in robust[1].items()})
    print(
        "chosen",
        score,
        config,
        "validation counts skip then times",
        np.bincount(slots[n:] + 1, minlength=9),
        "fixed",
        TIMES[int(m["fixed"])],
    )
    for j, (slot, choices) in enumerate(
        infer(m, [x[n:] for x in enc], [x[n:] for x in rgb])
    ):
        assert slot == slots[j + n]
        assert choices == [ACTIONS[i] for i in a[j + n]]
    return m


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dev", type=Path)
    p.add_argument("file", type=Path)
    args = p.parse_args()
    np.savez_compressed(args.file, **fit(args.dev))
