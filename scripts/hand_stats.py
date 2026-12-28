"""Paired estimates for tabletop reach, recovery, handover and in-hand control.

The independent unit is a scene *pair*. Cluster the two counterweights and
all of their attempts together. Include missing attempts as failures.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "outputs/v5"
DRAWS = 6000
SEED = 5219031
TRACK = (
    "reaction_ms",
    "wrist_ms",
    "tracking_mae_mm",
    "ahead_mae_mm",
    "at_descent_mm",
    "target_max_mm",
)
MODES = ["predict", "last", "long", "loose", "fixed"]


def read(path):
    return json.loads(path.read_text())


def save(path, summary):
    path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def records(path):
    x = [json.loads(w) for w in (path / "results.jsonl").read_text().splitlines()]
    p = read(path / "protocol.json")
    assert [a["case"] for a in x] == p["cases"]
    assert [a["id"] for a in x] == list(range(len(x)))
    assert len(x) % 2 == 0
    for a, b in zip(x[::2], x[1::2]):
        c, d = [v["case"] for v in (a, b)]
        assert c["sign"] == -1 and d["sign"] == 1
        assert dict(c, sign=1, z=[c["z"][0], -c["z"][1], c["z"][2]]) == d
    return x


def groups(rows):
    yield "all", rows
    for g in dict.fromkeys(x["case"]["group"] for x in rows):
        yield g, [x for x in rows if x["case"]["group"] == g]


def dist(a):
    data = np.array([v for v in a if v is not None], dtype=float)
    data = data[np.isfinite(data)]
    if not len(data):
        return {"n": 0}
    return {
        "n": len(data),
        "mean": float(data.mean()),
        "p50": float(np.median(data)),
        "p90": float(np.quantile(data, 0.90)),
        "p99": float(np.quantile(data, 0.99)),
    }


def resample(rows):
    rng = np.random.default_rng(SEED)
    tags = np.array([r["case"]["group"] for r in rows[::2]])
    blocks = []
    for group in dict.fromkeys(tags):
        ix = np.flatnonzero(tags == group)
        blocks.append(rng.choice(ix, (DRAWS, len(ix))))
    return np.concatenate(blocks, axis=1)


def paired(a, b, draws, *, binary=False):
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    finite = np.isfinite(a) & np.isfinite(b)
    n = int(finite.sum())
    if not n:
        return {"n": 0}
    factor = 100.0 if binary else 1.0
    x = np.where(finite, a - b, 0.0) * factor
    num = x.reshape(-1, 2).sum(1)[draws].sum(1)
    den = finite.reshape(-1, 2).sum(1)[draws].sum(1)
    result = {
        "n": n,
        "mean_difference": float(x.sum() / n),
        "ci95": np.quantile(num[den > 0] / den[den > 0], [0.025, 0.975]).tolist(),
    }
    if binary:
        result.update(gains=int((x > 0).sum()), losses=int((x < 0).sum()))
    return result


def metric(x, k):
    if k == "first":
        return x["success"] and x["tries"] == 1
    if k == "all_three":
        return (
            len(x["spin"]) == 3 and x["safe"] and all(s["success"] for s in x["spin"])
        )
    if k.startswith("attempt"):
        index = int(k[-1]) - 1
        return (
            len(x["spin"]) > index
            and x["spin"][index]["success"]
            and x["spin"][index]["prefix_safe"]
        )
    if k in TRACK:
        return x["tracking"][k] if x["tracking"] else None
    return x[k]


def numbers(rows, key):
    return [metric(r, key) for r in rows]


def contrast(a, b, *, spin=False):
    assert [r["case"] for r in a] == [r["case"] for r in b]
    draws = resample(a)
    binary = (
        ["attempt1", "attempt2", "attempt3", "all_three", "acquired", "transferred"]
        if spin
        else ["first"]
    )
    binary += ["success", "safe"]
    fields = ["elapsed_ms"] if spin else ["elapsed_ms", *TRACK]
    return {
        k: paired(numbers(a, k), numbers(b, k), draws, binary=k in binary)
        for k in [*binary, *fields]
    }


def summary(a):
    first = [next((e for e in x["events"] if e["state"] == "approach"), {}) for x in a]
    probes = [x["tracking"] for x in a if x["tracking"]]
    servo = [e["servo"] for e in first if "servo" in e]
    return dict(
        n=len(a),
        initial=sum(numbers(a, "first")),
        acquired=sum(numbers(a, "success")),
        safe=sum(numbers(a, "safe")),
        first_both=int(np.all(np.array(numbers(a, "first")).reshape(-1, 2), 1).sum()),
        both=int(np.all(np.array(numbers(a, "success")).reshape(-1, 2), 1).sum()),
        false_hold=sum(x["declared"] and not x["held"] for x in a),
        first_target_before_stimulus=sum(s["early"] for s in probes),
        aborted=sum(s["abort_descent"] for s in servo),
        pause_ms=dist([s["pause_ms"] for s in servo]),
        first_duration_ms=dist(
            [
                next(
                    (
                        e["t"] - y["t"]
                        for e in r["events"]
                        if e["state"] in ("held", "recover")
                    ),
                    None,
                )
                for r, y in zip(a, first)
                if y
            ]
        ),
        elapsed_ms=dist(numbers(a, "elapsed_ms")),
        **{k: dist(numbers(a, k)) for k in TRACK},
    )


def guidance(path, modes):
    data = {k: records(path / k) for k in modes}
    report = {
        "blocks": "Same scene with opposite ballast. Resample pairs within each disturbance group.",
        "draws": DRAWS,
        "seed": SEED,
        "metrics": {},
        "contrasts": {},
    }
    for k, a in data.items():
        report["metrics"][k] = {g: summary(x) for g, x in groups(a)}
        print(
            k,
            report["metrics"][k]["all"]["initial"],
            report["metrics"][k]["all"]["acquired"],
        )
    name = modes[0]
    for k in modes[1:]:
        report["contrasts"][name + "_minus_" + k] = {
            g: contrast(x, y)
            for (g, x), (_, y) in zip(groups(data[name]), groups(data[k]))
        }
    save(path / "contrasts.json", report)


def scene(a):
    first = [
        (x, next(e for e in x["events"] if e["state"] == "spin"))
        for x in a
        if x["spin"]
    ]
    turns = [s for x in a for s in x["spin"] if "net" in s]
    pre = []
    post = []
    true = []
    Mass = []
    friction = []
    # Direction is the sign inferred by the controller. The desk sensor
    # uses colour identity to map the visible shaft into the palm frame.
    for x, e in first:
        if "after" not in e:
            continue
        z = x["case"]["z"]
        true.append(z[1] * e["direction"])
        pre.append(e["before"][1])
        post.append(e["after"][1])
        Mass.append(abs(e["after"][0] - z[0]))
        friction.append(abs(e["after"][2] - z[2]))

    def balance(v):
        err = np.array(v) - np.array(true)
        return {
            "mae_mm": dist(abs(err)),
            "right_sign": int((np.array(v) * true > 0.0).sum()),
            "no_direction": int((np.array(v) == 0.0).sum()),
        }

    initial = [x["spin"][0] for x in a if x["spin"] and "net" in x["spin"][0]]
    success = np.array([x["success"] for x in a])
    violations = Counter(k for x in a for k in x["violations_ms"])
    return {
        "n": len(a),
        "starts": len(first),
        "initial_grasps": sum(x["acquired"] for x in a),
        "true_holds": sum(x["declared"] and x["held"] for x in a),
        "transfer": sum(x["transferred"] for x in a),
        "success": int(success.sum()),
        "both": int(success.reshape(-1, 2).all(1).sum()),
        "all_three": sum(numbers(a, "all_three")),
        "by_attempt_prefix_safe": [
            sum(numbers(a, "attempt" + str(k))) for k in range(1, 4)
        ],
        "within_prefix_safe": [
            sum(
                any(s["success"] and s["prefix_safe"] for s in x["spin"][:j]) for x in a
            )
            for j in [1, 2, 3]
        ],
        "within_full_safe": [
            sum(x["success"] and any(s["success"] for s in x["spin"][:j]) for x in a)
            for j in [1, 2, 3]
        ],
        "both_within": int(success.reshape(-1, 2).all(1).sum()),
        "violations": dict(violations),
        "mass_error_g": dist(Mass),
        "friction_error": dist(friction),
        "early": balance(pre),
        "updated": balance(post),
        "tried": [sum(len(x["spin"]) > i for x in a) for i in range(3)],
        "all_attempts": len(turns),
        "wrist_mrad": dist([s["wrist_mrad"] for s in turns]),
        "failed_cycles": dict(Counter(w for t in initial for w in t["reasons"])),
        "elapsed_ms": dist([x["elapsed_ms"] for x in a]),
        "travel_rad": dist([s["travel_rad"] for s in turns]),
        "effort": dist([s["effort"] for s in turns]),
        "work_J": dist([s["work_J"] for s in turns]),
    }


def desk(folder, others):
    rows = records(folder)
    report = {
        "draws": DRAWS,
        "seed": SEED,
        "metrics": {g: scene(x) for g, x in groups(rows)},
        "contrasts": {},
    }
    for path in others:
        b = records(path)
        keys = {(r["case"]["group"], r["case"]["pair"], r["case"]["sign"]) for r in b}
        subset = [
            r
            for r in rows
            if (r["case"]["group"], r["case"]["pair"], r["case"]["sign"]) in keys
        ]
        report["contrasts"][folder.name + "_minus_" + path.name] = {
            g: contrast(a, c, spin=True)
            for (g, a), (_, c) in zip(groups(subset), groups(b))
        }
    save(folder / "contrasts.json", report)
    for g, x in report["metrics"].items():
        print(g, x["n"], x["within_full_safe"], x["both"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--guidance", type=Path)
    p.add_argument("--modes", nargs="+", default=MODES)
    p.add_argument("--desk", type=Path)
    p.add_argument("--compare", type=Path, nargs="*", default=[])
    opt = p.parse_args()
    if opt.guidance:
        guidance(opt.guidance, opt.modes)
    if opt.desk:
        desk(opt.desk, opt.compare)
    if not opt.desk and not opt.guidance:
        guidance(ROOT / "guidance", opt.modes)
