"""Report availability, choice, calibration and interior gaps as separate facts."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from relook_policy import infer
from thumb_defer_evidence import average, plain, table
from thumb_defer_fit import sha
from thumb_defer_sim import data
from thumb_defer_source import CLOCKS
from thumb_defer_source import DEST as PARENT
from thumb_room_census import SUBSTEPS
from thumb_room_evidence import effect
from thumb_room_sim import STEPS
from thumb_signal_trials import DEST
from thumb_slots_fit import MODEL, SLOTS, fit, labels, load, propose
from thumb_slots_grid import check, index, more, tasks
from thumb_slots_live import verify

FILES = (
    "cues.npz",
    "inner.npz",
    "offer.json",
    "intermediate.npz",
    "slot_live.csv",
    "live.csv",
)


def predictions(model, preview):
    n = len(preview)
    choice, scores = propose(model, preview[:, 0])
    fixed = np.asarray(model["probability"])
    assert int(fixed.argmax()) == model["fixed"]
    result = {
        "fixed": np.broadcast_to(fixed, (n, len(fixed))),
        "full": scores,
        "image": infer(model["image"], preview[:, 0, :6]),
        "tiny": infer(model["tiny"], preview[:, 0]),
        "at_release": infer(model["at_release"], preview[:, 1]),
    }
    assert np.array_equal(scores.argmax(1), choice)
    return result


def inspect(d, extra, rows):
    """Unknown interior entries stay unknown. No interpolation of scores."""
    tests = np.full((len(d["seed"]), 21, len(STEPS)), -1, dtype=np.int8)
    tests[:, CLOCKS] = d["grid"][:, :, 0, :, 0] == 1
    for i, (s, a, t) in enumerate(
        zip(extra["seed"], extra["sub"], extra["ms"], strict=True)
    ):
        j = rows[s, a]
        assert (tests[j, t] == -1).all()
        tests[j, t] = extra["grid"][i, :, 0] == 1
    return tests


def interval(tests, slots, both):
    """Require all integer ticks if the five-millisecond tests allow it."""
    if not np.isin(both, (0, 1)).all():
        raise ValueError("expected one binary endpoint result per pair")
    both = np.asarray(both, dtype=bool)
    lo = np.asarray(SLOTS)[slots, 0]
    ticks = lo[:, None] + np.arange(11)
    sample = tests[np.arange(len(lo))[:, None], ticks]
    good = (sample == 1).all(-1)
    assert np.array_equal(good[:, 0] & good[:, 10], both)
    scheduled = both & good[:, 5]
    assert (sample[scheduled] >= 0).all()
    dense = good.all(-1)
    assert not (dense & ~scheduled).any()
    failed = np.flatnonzero(scheduled & ~dense)
    first = np.full(len(lo), -1)
    speed = np.full(len(lo), 99)
    for i in failed:
        t, k = np.argwhere(sample[i] == 0)[0]
        first[i], speed[i] = ticks[i, t], STEPS[k]
    return scheduled, dense, first, speed


def binary_error(p, y):
    return round(float(((p - y) ** 2).mean()), 6)


def stratify(model, prediction, truth, possible, fixed_ok):
    cut, top = model["cuts"]
    level = np.where(prediction < cut, 0, np.where(prediction > top, 2, 1))
    result = {}
    for k, tag in enumerate(("low", "middle", "high")):
        mask = level == k
        result[tag] = {
            "n": mask.sum(),
            "predicted": average(prediction[mask]),
            "rate": average(truth[mask]),
            "passed": truth[mask].sum(),
            "failed": (~truth[mask]).sum(),
            "fixed_passed": fixed_ok[mask].sum(),
            "missed_alternative": (possible & ~truth & mask).sum(),
            "no_pair": (~possible & mask).sum(),
        }
    return result, level


def analyze(model, d, tests, sub):
    mask = d["sub"] == sub
    scores = predictions(model, d["preview"][mask])
    grid = d["grid"][mask, :, 0]
    y = labels(grid)
    n = len(y)
    r = np.arange(n)
    ok = grid[..., 0] == 1
    limit = grid[..., 1] == 0
    known = np.isfinite(grid[..., 1])
    y0 = y[:, model["fixed"]]
    points = np.array(SLOTS) // 5
    p0 = points[model["fixed"]]
    # Keep the early and late answer matched across changes to the proposed pair.
    base, prior = ok[:, p0], limit[:, p0]
    out = {
        "n": n,
        "any": y.any(-1).sum(),
        "all": y.all(-1).sum(),
        "by_pair": y.sum(0),
        "methods": {},
    }
    detail = []
    exact = {}
    for j, (name, forecast) in enumerate(scores.items()):
        k = forecast.argmax(1)
        reported = forecast[r, k]
        z = y[r, k]
        at = points[k]
        observed = ok[r[:, None], at]
        cost = limit[r[:, None], at]
        unknown = ~known[r[:, None], at]
        marginal = np.asarray(model["probability"])[k]
        freq = np.bincount(k, minlength=3)
        both = observed.all((1, 2))
        np.testing.assert_array_equal(z, both)
        stat = {
            "versus_fixed": effect(z, y0, 300001 + sub * 101 + j),
            "chosen": freq,
            "reassigned_expectation": round(float(y.mean(0) @ freq), 3),
            "lost_any": (base & ~observed).any((1, 2)).sum(),
            "new_limit": (cost & ~prior).any((1, 2)).sum(),
            "limit": cost.any((1, 2)).sum(),
            "unknown": unknown.any((1, 2)).sum(),
            "early_three": observed[:, 0].all(-1).sum(),
            "late_three": observed[:, 1].all(-1).sum(),
            "suggested_ms": (at * 5).sum(0),
            "estimated": average(reported),
            "actual": average(z),
            "brier": binary_error(reported, z),
            "brier_frequency": binary_error(marginal, z),
        }
        out["methods"][name] = stat
        if name not in ("fixed", "full"):
            continue
        mid, dense, first, delta = interval(tests[mask], k, z)
        exact[name] = dense
        stat.update(
            {
                "with_midpoint": mid.sum(),
                "all_eleven": dense.sum(),
                "lost_at_midpoint": (z & ~mid).sum(),
                "lost_inside": (mid & ~dense).sum(),
            }
        )
        if name == "full":
            out["confidence"], level = stratify(model, reported, z, y.any(1), y0)
        for i, s in enumerate(d["seed"][mask]):
            detail.append(
                {
                    "seed": s,
                    "sub": sub,
                    "method": name,
                    "early_ms": SLOTS[k[i]][0],
                    "late_ms": SLOTS[k[i]][1],
                    "score": reported[i],
                    "band": ("low", "middle", "high")[level[i]]
                    if name == "full"
                    else "",
                    "early": int(observed[i, 0].all()),
                    "late": int(observed[i, 1].all()),
                    "both": int(z[i]),
                    "with_midpoint": int(mid[i]),
                    "all_eleven": int(dense[i]),
                    "failed_ms_if_middle_passed": first[i] if first[i] >= 0 else "",
                    "failed_speed_if_middle_passed": delta[i] if first[i] >= 0 else "",
                    "available_pairs": "".join(str(int(v)) for v in y[i]),
                    "limit": int(cost[i].any()),
                    "unknown": int(unknown[i].any()),
                    "new_limit": int((cost[i] & ~prior[i]).any()),
                    "lost_any": int((base[i] & ~observed[i]).any()),
                }
            )
    out["eleven"] = effect(exact["full"], exact["fixed"], 300701 + sub)
    return out, detail


def report(folder, out, physics=False):
    if not __debug__:
        raise RuntimeError("enable assertions")
    model = load(folder)
    d = data(folder / "cues.npz")
    inner = data(folder / "inner.npz")
    extra = data(folder / "intermediate.npz")
    assert extra["offer"] == sha(folder / "offer.json") and extra["source"] == sha(
        folder / "cues.npz"
    )
    work = tasks(folder, d)
    overlap = check(work, extra, d, inner)
    idx = index(d)
    matrix = inspect(d, extra, idx)
    test = {
        "plan": MODEL,
        "n_development": model["n"],
        "fixed": model["fixed"],
        "cuts": model["cuts"],
        "n_middle": len(extra["seed"]),
        "overlap": overlap,
        "fresh": verify(folder, d),
        "sub": {},
        "hashes": {name: sha(folder / name) for name in FILES},
    }
    detail = []
    for sub in SUBSTEPS:
        stat, rows = analyze(model, d, matrix, sub)
        test["sub"][str(sub)] = stat
        detail.extend(rows)
        print(sub, stat["methods"]["full"]["versus_fixed"], flush=True)
        if physics:
            group = [k for k in work if k[0][0][3] == sub]
            if group:
                item = group[len(group) // 2]
                for record in more(item):
                    ix = (
                        (extra["seed"] == record["seed"])
                        & (extra["sub"] == sub)
                        & (extra["ms"] == record["ms"])
                    )
                    assert ix.sum() == 1
                    for key, value in record.items():
                        np.testing.assert_array_equal(extra[key][ix][0], value)
                print("reproduced", sub, item[0][0][0], len(item[1]), flush=True)
    table(out / "slots.csv", detail)
    (out / "slots.json").write_text(
        json.dumps(test, default=plain, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path, nargs="?", default=DEST)
    p.add_argument("--parent", type=Path, default=PARENT)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--physics", action="store_true")
    a = p.parse_args()
    if a.verify:
        assert fit(a.parent) == (a.folder / "offer.json").read_bytes()
        with tempfile.TemporaryDirectory(prefix="slot-review-") as tmp:
            target = Path(tmp)
            report(a.folder, target, a.physics)
            for name in ("slots.json", "slots.csv"):
                if (a.folder / name).read_bytes() != (target / name).read_bytes():
                    raise ValueError(("slot review differs", name))
                print("identical", name)
    else:
        report(a.folder, a.folder, a.physics)
