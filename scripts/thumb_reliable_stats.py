"""Pair each decision with the exact simulated catch. No training on these cases."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from thumb_attention import decide as old_decide
from thumb_attention_stats import key, read, write
from thumb_once import choose, load
from thumb_reliable import decide, model, predict
from thumb_reliable_data import test_cases
from thumb_reliable_drift import adaptive, early_means, score
from thumb_reliable_fit import FAULTS, observed


def reference(folder, split):
    table = defaultdict(dict)
    for r in read(folder / "reference.csv"):
        a = int(r["action"])
        by_action = table[key(r)]
        assert a not in by_action
        assert r["writes"] == "1150" and r["closed"] == "1"
        assert int(r["passed"]) == all(
            int(r[k]) for k in ("turn", "solo", "safe", "stable")
        )
        assert int(r["frames"]) == int(r["policy"] == "C")
        by_action[a] = r
    assert list(table) == list(test_cases(split))
    rule = load()[1]["C"]
    for options in table.values():
        (b,) = [r for r in options.values() if r["policy"] == "C"]
        c = choose(rule, [float(b["x"]), float(b["y"])] if b["x"] else None)
        assert int(b["action"]) == c and set(options) == {1, 3, c}
    return table


def decisions(q, table, split):
    m = model()
    seeds = [s for g, s, b in table]
    for mode in FAULTS:
        w, err = observed(q, seeds, mode)
        outputs = predict(w, m)
        logits = (
            score(early_means(q, seeds, mode))
            if split == "confirm"
            else [None] * len(q)
        )
        for case, prob, v, e, z in zip(table, outputs, w, err, logits, strict=True):
            group, seed, sub = case
            options = table[case]
            (c,) = [i for i, r in options.items() if r["policy"] == "C"]
            ip = round(v[7, 4] * 40)
            # Non-learned comparison: remove estimated affine error from band.
            residual = (v - m["reference"])[:3, 4]
            estimated = residual.mean() + 5.1 * (residual[2] - residual[0]) / 2
            calibrated = round(ip - 40 * estimated)
            preferred = 1 if prob[0] <= prob[1] else 3
            row = {
                "mode": mode,
                "group": group,
                "seed": seed,
                "substeps": sub,
                "ip_sum": ip,
                "corrected_sum": calibrated,
                "err_urad": round(float(e), 5),
                "bad": int(abs(e) > 50),
                "p1": float(prob[0]),
                "p3": float(prob[1]),
                "fault": float(prob[2]),
                "C": c,
                "reliable": decide(prob, m),
                "economy": decide(prob, {"threshold": (0.05, 0.02)}),
                "band": old_decide("band", [0] * 24 + [ip]),
                "linear": old_decide("band", [0] * 24 + [calibrated]),
                "joint": preferred,
                "single_limit": "C" if min(prob[:2]) > m["threshold"][0] else preferred,
            }
            if z is not None:
                row.update(z=float(z), adaptive=adaptive(prob, z))
            yield row


def verify_live(folder, table, rows, split):
    actual = read(folder / "live.csv")
    confirm = split == "confirm"
    policy = "adaptive" if confirm else "reliable"
    modes = ("both", "fastwalk") if confirm else ("both",)
    expected = {
        (key(r), r["mode"]): r
        for r in rows
        if r["mode"] in modes and (confirm or int(r["seed"]) < 1700000)
    }
    assert len(actual) == len(expected) == 1536
    for r in actual:
        b = expected.pop((key(r), r.get("mode", "both")))
        assert r["policy"] == policy and r["ip_sum"] == b["ip_sum"]
        fields = ("p1", "p3", "fault", "z") if confirm else ("p1", "p3", "fault")
        np.testing.assert_allclose(
            [float(r[k]) for k in fields], [float(b[k]) for k in fields], atol=3e-6
        )
        look = b[policy] == "C"
        action = int(b["C"] if look else b[policy])
        assert int(r["action"]) == action and int(r["frames"]) == int(look)
        truth = table[key(r)][action]
        assert all(
            r[k] == truth[k] for k in truth if k not in ("policy", "frames", "x", "y")
        )
    assert not expected


def summary(folder, split):
    table = reference(folder, split)
    rows = read(folder / "decisions.csv")
    assert [(r["mode"], key(r)) for r in rows] == [
        (mode, k) for mode in FAULTS for k in table
    ]
    verify_live(folder, table, rows, split)
    blocks = defaultdict(list)
    for r in rows:
        g, s, b = key(r)
        blocks[
            r["mode"], "main" if s < 1700000 or split == "confirm" else "transfer", 0
        ].append(r)
        blocks[r["mode"], g, b].append(r)
    for (mode, g, b), cases in blocks.items():
        bad = np.array([int(r["bad"]) for r in cases])
        fault = np.array([float(r["fault"]) for r in cases])
        auc = (
            round(float(roc_auc_score(bad, fault)), 5) if bad.min() != bad.max() else ""
        )
        names = ["C", "band", "linear", "joint", "single_limit", "reliable", "economy"]
        if split == "confirm":
            names.append("adaptive")
        for name in names:
            n = len(cases)
            counts = {
                "frames": 0,
                "passed": 0,
                "gain": 0,
                "loss": 0,
                "unsafe": 0,
                "bad_frames": 0,
                "skip_pass": 0,
            }
            for r in cases:
                opts = table[key(r)]
                base = int(opts[int(r["C"])]["passed"])
                look = name == "C" or r[name] == "C"
                result = opts[int(r["C"] if look else r[name])]
                ok = int(result["passed"])
                counts["frames"] += int(look)
                counts["passed"] += ok
                counts["gain"] += int(ok > base)
                counts["loss"] += int(ok < base)
                counts["unsafe"] += int(result["safe"] == "0")
                counts["bad_frames"] += int(r["bad"]) * int(look)
                counts["skip_pass"] += ok * int(not look)
            yield {
                "mode": mode,
                "group": g,
                "substeps": b,
                "policy": name,
                "n": n,
                **counts,
                "bad": int(bad.sum()),
                "detected": int(bad[fault >= 0.5].sum()),
                "false_alarm": int((1 - bad)[fault >= 0.5].sum()),
                "auc": auc,
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    split = "confirm" if args.confirm else "test"
    path = args.folder
    if args.check:
        assert [
            {k: str(v) for k, v in r.items()} for r in summary(path, split)
        ] == read(path / "summary.csv")
    else:
        write(
            path / "decisions.csv",
            list(
                decisions(
                    np.load(path / (split + ".npy")), reference(path, split), split
                )
            ),
        )
        write(path / "summary.csv", list(summary(path, split)))
