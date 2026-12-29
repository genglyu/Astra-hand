"""Can pre-flick observations distinguish probable success from disturbance tolerance?

Shadow scores have no access to physics, the intervention, labels or integration step.
Nothing is withheld or stopped. The unmodified controller runs on every selected start.
"""

import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from relook_policy import forest, infer
from scipy.stats import rankdata
from thumb_pause_data import write_csv
from thumb_relook_audit import rows
from thumb_relook_data import branch, cases, pool
from thumb_relook_fast import Fork
from thumb_relook_handover import compare, controls
from thumb_relook_reflex import LEAD, feedback, measured, strike
from thumb_relook_rust import execute

GRID = (0, -1, 1, -0.75, -0.5, -0.25, 0.25, 0.5, 0.75)
METHODS = ("strike", "nominal", "three", "conditional")
PROTOCOL = {
    "seeds": [6270000, 6272400, 6270480],
    "preselect": "predicted delay > 89 ms, no exclusion based on final outcome",
    "score_when": "local policy regripped and actually launched, retain all other counts",
    "read_until_ms": -LEAD,
    "grid_mm_s": GRID,
    "primary": "within each step, AUC for 3/3 among nominal successes using conditional score",
    "secondary": "9/9 stress, upper quartile thresholds frozen on 626 series; no refusal is executed",
    "replicates": 5000,
    "rng": 8229,
}


def inputs(x, index):
    a = np.asarray(index)
    if not np.issubdtype(a.dtype, np.integer) or (a < 0).any() or (a >= 7).any():
        raise ValueError("expected one of seven index-finger corrections")
    return np.concatenate((np.eye(7)[a], x), axis=-1)


def development(folder, split):
    with np.load(folder / f"{split}_reflex.npz") as z:
        x = z["x"]
        if split == "confirm":
            data = rows(folder, "options.csv")
            seed, sub, chosen = (
                np.array([int(r[k]) for r in data]) for k in ("seed", "sub", "selected")
            )
            y = np.array(
                [
                    [int(r[k][a]) for k in ("nominal", "minus", "plus")]
                    for r, a in zip(data, chosen, strict=True)
                ]
            )
        else:
            seed, sub, chosen = z["seed"], z["sub"], z["selected"]
            y = z["y"][np.arange(len(seed)), :, chosen]
    assert y.shape == (len(x), 3) and x.shape == (len(seed), 179)
    mask = sub != 4
    return seed[mask], inputs(x[mask], chosen[mask]), y[mask]


def samples():
    return [
        c
        for sub in (1, 2, 4)
        for c in cases("tolerance", sub)
        if branch(c) and (sub != 4 or c[0] < PROTOCOL["seeds"][2])
    ]


def predict(models, x):
    return np.stack(
        [infer(models[k], x[..., :7] if k == "strike" else x)[..., 0] for k in METHODS],
        axis=-1,
    )


def fit(folder):
    old = [development(folder, s) for s in ("train", "cal", "confirm")]
    seed, x, y = (np.concatenate(parts) for parts in zip(*old, strict=True))
    # Freeze thresholds from the score distribution only, before testing 627.
    with np.load(folder / "fresh_reflex.npz") as z:
        use = z["sub"] != 4
        held = z["seed"][use]
        calibration = inputs(z["x"][use], z["selected"][use])
    assert not set(seed) & set(held)
    assert not (set(seed) | set(held)) & {c[0] for c in samples()}
    complete = y[:, 0].astype(bool)
    all_three = y.min(1)

    def train(z, labels):
        return forest(z, labels, trees=32, depth=5, leaf=8)

    models = {
        "strike": train(x[:, :7], all_three),
        "nominal": train(x, y[:, 0]),
        "three": train(x, all_three),
        "conditional": train(x[complete], all_three[complete]),
    }
    thresholds = np.quantile(predict(models, calibration), 0.75, axis=0)
    settings = {
        "protocol": PROTOCOL,
        "n_fit": len(x),
        "n_conditional": int(complete.sum()),
        "n_cal": len(held),
        "upper_quartile": thresholds.tolist(),
        "methods": METHODS,
        "models": models,
    }
    record = json.dumps(settings, separators=(",", ":"), allow_nan=False) + "\n"
    path = folder / "tolerance.json"
    if path.exists():
        assert path.read_text() == record
    else:
        path.write_text(record)
    print({k: v for k, v in settings.items() if k not in ("models", "protocol")})


@lru_cache
def frozen(folder):
    m = json.loads((folder / "tolerance.json").read_text())
    assert (
        m["protocol"] == json.loads(json.dumps(PROTOCOL))
        and tuple(m["methods"]) == METHODS
    )
    return m


def observe(job):
    folder, c = job
    row, _, s = execute((folder, c, "local"), True)
    output = dict.fromkeys(METHODS, "")
    if row["status"] == "launched" and row["regrip"]:
        # Use only the closed prefix. This is a causal replay, not a stop decision.
        t = s.launch - LEAD
        features = feedback(s.encoder[: t + 1], s.pad[: t + 1], t)
        p = predict(frozen(folder)["models"], inputs(features, strike(s.action)))
        output.update(zip(METHODS, p.tolist(), strict=True))
    return row | output


def validate(c, r):
    assert (c[0], c[3], c[4], c[5]) == tuple(
        int(r[k]) for k in ("seed", "sub", "delay", "eta")
    )
    assert r["hold"] == "1" and r["policy"] == "local" and r["stamp"] == "0"
    assert int(r["ok"]) == (r["outcome"] == "success")
    launch = r["status"] == "launched"
    assert launch == (r["outcome"] != "unknown")
    if launch:
        assert int(r["writes"]) == int(r["launch"]) + 1040
    eligible = launch and r["regrip"] == "1"
    for k in METHODS:
        if eligible:
            assert 0 <= float(r[k]) <= 1
        else:
            assert not r[k]
    return eligible


def collect(folder, n):
    frozen(folder)
    path = folder / "tolerance_rust.csv"
    done = rows(folder, path.name) if path.exists() else []
    work = samples()
    for i, r in enumerate(done):
        validate(work[i], r)
    with path.open("a") as out, pool(n) as w:
        writer = None
        for i, r in enumerate(
            w.map(observe, [(folder, c) for c in work[len(done) :]], buffersize=3 * n),
            len(done),
        ):
            if writer is None:
                writer = csv.DictWriter(out, fieldnames=list(r), lineterminator="\n")
                if not out.tell():
                    writer.writeheader()
            writer.writerow(r)
            out.flush()
            if i % 100 == 0:
                print("tolerance", i, len(work), flush=True)


def check_branch(job):
    c, r = job
    launch = int(r["launch"])
    a = int(r["action"])
    f = Fork(c, controls(c, a), launch)
    return inputs(measured(f, launch), strike(a)), compare(job, offsets=GRID)


def selected(folder):
    for c, r in zip(samples(), rows(folder, "tolerance_rust.csv"), strict=True):
        if validate(c, r):
            yield c, r


def stress(folder, n):
    chosen = list(selected(folder))
    with pool(n) as w:
        x, points = zip(*w.map(check_branch, chosen, buffersize=n * 2), strict=True)
    expected = np.array([[float(r[k]) for k in METHODS] for _, r in chosen])
    np.testing.assert_array_equal(
        predict(frozen(folder)["models"], np.stack(x)), expected
    )
    write_csv(folder / "tolerance_grid.csv", [r for group in points for r in group])


def discrimination(labels, score, sub):
    """ROC area and stratified paired-start bootstrap interval, respecting ties."""
    pos = score[labels]
    neg = score[~labels]
    if min(len(pos), len(neg)) == 0:
        return ("", "", "")
    wins = (pos[:, None] > neg) + 0.5 * (pos[:, None] == neg)
    area = wins.mean()
    u = rankdata(score)[labels].sum() - len(pos) * (len(pos) + 1) / 2
    assert abs(area - u / (len(pos) * len(neg))) < 1e-12
    rng = np.random.default_rng([PROTOCOL["rng"], sub])
    n = PROTOCOL["replicates"]
    a = rng.multinomial(len(pos), np.full(len(pos), 1 / len(pos)), size=n)
    b = rng.multinomial(len(neg), np.full(len(neg), 1 / len(neg)), size=n)
    boot = ((a @ wins) * b).sum(1) / wins.size
    return tuple(round(float(v), 4) for v in (area, *np.quantile(boot, [0.025, 0.975])))


def summarize(folder):
    spec = frozen(folder)
    census = rows(folder, "tolerance_rust.csv")
    chosen = list(selected(folder))
    grid = rows(folder, "tolerance_grid.csv")
    assert len(grid) == len(chosen) * len(GRID)
    for i, (c, r) in enumerate(chosen):
        batch = grid[i * len(GRID) : (i + 1) * len(GRID)]
        assert batch[0]["ok"] == r["ok"]
        assert tuple(float(j["delta_mm_s"]) for j in batch) == GRID
        for point in batch:
            assert all(
                r[k] == point[k]
                for k in ("seed", "sub", "action", "launch", "restored")
            )
            assert all(
                point[k] == batch[0][k]
                for k in ("vy_mm_s", "dist_mm", "tilt_deg", "error_mrad")
            )
    labels = np.array([int(r["ok"]) for r in grid], dtype=bool).reshape(
        len(chosen), len(GRID)
    )
    scores = np.array([[float(r[k]) for k in METHODS] for _, r in chosen])
    for sub in (1, 2, 4):
        all_rows = [r for r in census if int(r["sub"]) == sub]
        mask = np.array([c[3] == sub for c, r in chosen])
        z = labels[mask]
        ok = z[:, 0]
        for width in (3, 9):
            robust = z[:, :width].all(axis=1)
            for j, k in enumerate(METHODS):
                score = scores[mask, j]
                high = score > spec["upper_quartile"][j]
                auc, low, upper = discrimination(robust[ok], score[ok], sub)
                yield {
                    "sub": sub,
                    "points": width,
                    "method": k,
                    "starts": len(all_rows),
                    "attempts": sum(r["regrip"] == "1" for r in all_rows),
                    "unknown": sum(r["outcome"] == "unknown" for r in all_rows),
                    "n": len(z),
                    "nominal": int(ok.sum()),
                    "robust": int(robust.sum()),
                    "high": int(high.sum()),
                    "high_ok": int((high & ok).sum()),
                    "high_robust": int((high & robust).sum()),
                    "conditional_auc": auc,
                    "low": low,
                    "upper": upper,
                }


def check_mixing(folder):
    """Post hoc only. Never use mixed-step pairs to claim a predictive benefit."""
    chosen = list(selected(folder))
    seed, sub = [np.array([c[i] for c, _ in chosen]) for i in (0, 3)]
    y = np.array(
        [int(r["ok"]) for r in rows(folder, "tolerance_grid.csv")], dtype=bool
    ).reshape(len(chosen), len(GRID))
    common = set(seed[sub == 1]) & set(seed[sub == 2])
    i = np.flatnonzero((sub == 1) & np.isin(seed, list(common)))
    j = np.flatnonzero((sub == 2) & np.isin(seed, list(common)))
    np.testing.assert_array_equal(seed[i], seed[j])
    nominal = y[:, 0] & (sub != 4)
    three = y[:, :3].all(axis=1)

    def area(label, score):
        pos = score[label, None]
        neg = score[~label][None, :]
        return round(float(((pos > neg) + 0.5 * (pos == neg)).mean()), 4)

    for index, method in enumerate(METHODS):
        p = np.array([float(r[method]) for _, r in chosen])
        high = (p > frozen(folder)["upper_quartile"][index]) & (sub != 4)
        yield {
            "method": method,
            "n": int(sum(sub != 4)),
            "common": len(i),
            "half_ms_higher": int((p[i] < p[j]).sum()),
            "equal": int((p[i] == p[j]).sum()),
            "half_ms_lower": int((p[i] > p[j]).sum()),
            "high": int(high.sum()),
            "high_three": int((high & three).sum()),
            "mixed_three_auc_given_nominal": area(three[nominal], p[nominal]),
            "mixed_step_auc": area(sub[sub != 4] == 2, p[sub != 4]),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--fit", action="store_true")
    p.add_argument("--baseline", action="store_true")
    p.add_argument("--stress", action="store_true")
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    if a.fit:
        fit(a.folder)
    if a.baseline:
        collect(a.folder, a.jobs)
    if a.stress:
        stress(a.folder, a.jobs)
    if a.stress or not (a.fit or a.baseline):
        write_csv(a.folder / "tolerance.csv", list(summarize(a.folder)))
        write_csv(a.folder / "tolerance_mixing.csv", list(check_mixing(a.folder)))
