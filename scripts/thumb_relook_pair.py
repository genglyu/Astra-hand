"""Composing learned thumb preparation and index-finger corrections.

Practice on earlier 624 regrips, choose a fallback margin on 626, assess on
628. Each branch has the *same* information until 40 ms after releasing the
second grasp. A joint decision needs no extra camera, hold time or command axis.
"""

import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from relook_policy import forest, infer
from thumb_pause import PHOTO, RETURN
from thumb_pause_data import write_csv
from thumb_relook_actions import BANK, apply
from thumb_relook_audit import difference, rows
from thumb_relook_data import EARLY, branch, cases, pool
from thumb_relook_fast import Fork
from thumb_relook_fit import feature
from thumb_relook_fresh import selected as calibration
from thumb_relook_grasp import H, check, regrip
from thumb_relook_handover import starts as practice
from thumb_relook_online import learned
from thumb_relook_return import UNIVERSAL
from thumb_relook_rust import SCALE, execute, integers

GRID = (0, -1, 1)
TREATMENTS = ("neither", "thumb", "index", "both")
# Exclude the duplicate zero offset. The return resets the index correction.
INDEX = (1, 2, 3, 5, 6, 7)
THUMB = tuple(range(8, 16))
STAGES = ("practice", "calibration", "assessment")
PROTOCOL = {
    "train": "624, both coarse steps, chosen regrips",
    "calibration": "626, both coarse steps, chosen regrips",
    "test": "628, predicted wait > 89 ms, all vetoes recorded, interventions only after regrip",
    "seeds": [6280000, 6282400, 6280480],
    "input": "second release +40ms, same local score vector and observations for all selectors",
    "scores": "0.5 * (nominal + all_three) - invalid - veto - any_limit",
    "calibrate": "relative to old: no nominal loss or extra invalid, veto, any_limit; prefer robust, nominal, fewer changes, higher margin",
    "primary": "3/3 paired change joint vs additive per step on all eligible regrips",
    "secondary": "old, single, no correction, whole held group, composed counterexamples, frozen margin",
    "grid_mm_s": GRID,
    "methods": ["old", "additive", "single", "joint", "calibrated"],
}


def starts(folder, stage):
    if stage == "assessment":
        for sub in (1, 2, 4):
            for c in cases("pair", sub):
                if branch(c) and (sub != 4 or c[0] < PROTOCOL["seeds"][2]):
                    yield c, None
    else:
        source = {"practice": practice, "calibration": calibration}[stage]
        for c, r in source(folder):
            if c[3] != 4:
                yield c, r


def proposals(scores):
    scores = np.asarray(scores)
    if scores.shape != (len(BANK),) or not np.isfinite(scores).all():
        raise ValueError("missing or invalid local score vector")
    thumb = THUMB[int(scores[list(THUMB)].argmax())]
    finger = INDEX[int(scores[list(INDEX)].argmax())]
    original = int(scores.argmax())
    # 0 denotes no amendment and 4 a zero index shift, physically identical.
    before = {0: 0, 4: 0, thumb: 1, finger: 2}[original]
    return thumb, finger, before


def compose(z, start, thumb, finger, chosen):
    if thumb not in THUMB or finger not in INDEX or chosen not in range(4):
        raise ValueError("unknown composition")
    if chosen & 1:
        z = apply(z, BANK[thumb], start)
    if chosen & 2:
        z = apply(z, BANK[finger], start)
    return z


def inputs(skill, summary, first, advice):
    obs = feature(summary, first, advice)
    scores = infer(skill["heads"][0], obs)
    # Both alternatives, and the baseline, are derived from the same estimate.
    thumb, finger, old = proposals(scores)
    return np.r_[obs, scores], thumb, finger, old


def features(folder, s):
    return inputs(learned(folder)["return"], s.summary, s.first, s.choice)


def replay(job):
    folder, c, old = job
    r, _, s = execute((folder, c, "local"), True)
    if old is not None:
        assert all(str(value) == old[k] for k, value in r.items() if value is not None)
    # Keep early refusals and ordinary trajectories. No success-based filtering.
    position = PHOTO + c[4] + H + EARLY
    keys = {"thumb": "", "index": "", "base": "", "x": ""}
    if s.again and s.writes > position and hasattr(s, "summary"):
        x, thumb, finger, base = features(folder, s)
        assert int(x[-len(BANK) :].argmax()) == r["action"]
        keys.update(
            thumb=thumb,
            index=finger,
            base=base,
            x=json.dumps(x.tolist(), separators=(",", ":"), allow_nan=False),
        )
    return r | keys


def validate(c, r):
    assert (c[0], c[3], c[4], c[5]) == tuple(
        int(r[k]) for k in ("seed", "sub", "delay", "eta")
    )
    assert r["policy"] == "local" and r["hold"] == "1" and r["stamp"] == "0"
    assert (r["outcome"] == "unknown") == (r["status"] != "launched")
    assert int(r["ok"]) == int(r["outcome"] == "success")
    if r["x"]:
        assert r["regrip"] == "1" and int(r["writes"]) > PHOTO + c[4] + H + EARLY
        x = np.array(json.loads(r["x"]))
        assert np.isfinite(x).all()
        assert proposals(x[-len(BANK) :]) == tuple(
            int(r[k]) for k in ("thumb", "index", "base")
        )
        assert int(x[-len(BANK) :].argmax()) == int(r["action"])
        return True
    assert not (r["thumb"] or r["index"] or r["base"])
    return False


def observed(folder, stage):
    for (c, _), r in zip(
        starts(folder, stage), rows(folder, f"pair_{stage}.csv"), strict=True
    ):
        if validate(c, r):
            yield c, r


def collect(folder, stage, n):
    path = folder / f"pair_{stage}.csv"
    done = rows(folder, path.name) if path.exists() else []
    items = list(starts(folder, stage))
    for i, r in enumerate(done):
        validate(items[i][0], r)
    assert len(done) <= len(items)
    with pool(n) as w, path.open("a") as f:
        writer = None
        for i, r in enumerate(
            w.map(
                replay,
                [(folder, *item) for item in items[len(done) :]],
                buffersize=3 * n,
            ),
            len(done),
        ):
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(r), lineterminator="\n")
                if not f.tell():
                    writer.writeheader()
            writer.writerow(r)
            f.flush()
            if i % 100 == 0:
                print(stage, i, len(items), flush=True)


def sweep(job):
    c, original = job
    delay, sub = c[4], c[3]
    reply = PHOTO + delay
    start = reply + H
    launch = start + RETURN
    thumb, finger, before = (int(original[k]) for k in ("thumb", "index", "base"))
    z = regrip(delay, UNIVERSAL)
    u = [integers(compose(z, start, thumb, finger, a)) / SCALE for a in range(4)]
    prior = integers(apply(z, BANK[int(original["action"])], start)) / SCALE
    np.testing.assert_array_equal(u[before], prior)
    for cmd in u:
        np.testing.assert_array_equal(cmd[: start + 50], prior[: start + 50])
    out = []
    for b in (0, 1):
        f = Fork(c, u[b], launch)
        v0 = f.d.qvel[23]
        # Until launch a change of the index alone cannot alter hand or pen.
        np.testing.assert_array_equal(u[b][:launch], u[b + 2][:launch])
        for index in (0, 2):
            a = b + index
            for delta in GRID:
                f.d.qvel[23] = v0 + delta / 1000
                r, t, side = f.evaluate(u[a], True, 0, True)
                check(r, t, side, f.sensor, reply, sub)
                assert r["again"] and r["sensed"] and r["contact_ok"]
                if a == before and not delta:
                    assert (original["status"] == "launched") == bool(r["ready"])
                    if r["ready"]:
                        for k in (
                            "ok",
                            "restored",
                            "safe",
                            "dist_mm",
                            "turn",
                            "solo",
                            "stable",
                            "degrees",
                            "depth_mm",
                            "coast_deg",
                        ):
                            assert float(original[k]) == r[k], (c, k, original[k], r[k])
                # A veto is unknown. Discard all downstream counterfactual effects.
                out.append(
                    {
                        "seed": c[0],
                        "sub": sub,
                        "variant": a,
                        "delta": delta,
                        "ready": r["ready"],
                        "vy_mm_s": v0 * 1000,
                        "ok": r["ok"],
                        **{
                            k: r[k] if r["ready"] else ""
                            for k in (
                                "restored",
                                "safe",
                                "turn",
                                "solo",
                                "stable",
                                "degrees",
                                "depth_mm",
                                "coast_deg",
                            )
                        },
                    }
                )
    return sorted(out, key=lambda r: (r["variant"], GRID.index(r["delta"])))


def grid(folder, stage, n):
    items = list(observed(folder, stage))
    path = folder / f"pair_{stage}_grid.csv"
    done = rows(folder, path.name) if path.exists() else []
    width = 4 * len(GRID)
    assert len(done) % width == 0 and len(done) <= len(items) * width
    for i, r in enumerate(done):
        c = items[i // width][0]
        assert (c[0], c[3]) == (int(r["seed"]), int(r["sub"]))
    with pool(n) as w, path.open("a") as f:
        writer = None
        for i, group in enumerate(
            w.map(sweep, items[len(done) // width :], buffersize=2 * n),
            len(done) // width,
        ):
            if writer is None:
                writer = csv.DictWriter(
                    f, fieldnames=list(group[0]), lineterminator="\n"
                )
                if not f.tell():
                    writer.writeheader()
            writer.writerows(group)
            f.flush()
            if i % 40 == 0:
                print(stage, "grid", i, len(items), flush=True)


def dataset(folder, stage):
    items = list(observed(folder, stage))
    points = rows(folder, f"pair_{stage}_grid.csv")
    assert len(points) == len(items) * 4 * len(GRID)
    x, y, base, seed, sub = [], [], [], [], []
    for i, (c, r) in enumerate(items):
        obs = np.array(json.loads(r["x"]))
        seed.append(c[0])
        sub.append(c[3])
        x.append(obs)
        base.append(int(r["base"]))
        at = []
        for a in range(4):
            j = (4 * i + a) * len(GRID)
            nominal = points[j]
            local = points[j : j + len(GRID)]
            for k, point in zip(GRID, local, strict=True):
                assert tuple(
                    int(point[f]) for f in ("seed", "sub", "variant", "delta")
                ) == (c[0], c[3], a, k)
                assert all(
                    point[f] == nominal[f] for f in ("ready", "restored", "vy_mm_s")
                )
                assert (
                    point["vy_mm_s"] == points[(4 * i + (a % 2)) * len(GRID)]["vy_mm_s"]
                )
                assert point["ready"] in ("0", "1")
                if point["ready"] == "0":
                    assert (
                        point["safe"] == point["restored"] == "" and point["ok"] == "0"
                    )
                else:
                    assert point["restored"] in ("0", "1") and point["safe"] in (
                        "0",
                        "1",
                    )
                    assert int(point["ok"]) == all(
                        point[f] == "1"
                        for f in ("turn", "solo", "stable", "safe", "restored")
                    )
            if a == base[-1]:
                assert nominal["ok"] == r["ok"]
                assert (
                    nominal["restored"] == r["restored"]
                    and nominal["safe"] == r["safe"]
                )
            at.append(
                [
                    int(nominal["ok"]),
                    int(all(p["ok"] == "1" for p in local)),
                    int(nominal["restored"] == "0"),
                    int(nominal["ready"] == "0"),
                    int(any(p["safe"] == "0" for p in local)),
                    int(nominal["safe"] == "0"),
                ]
            )
        y.append(at)
    return {
        "x": np.stack(x),
        "y": np.array(y),
        "base": np.array(base),
        "seed": np.array(seed),
        "sub": np.array(sub),
    }


def choices(p, base, margin):
    score = np.asarray(p)
    if score.shape != (4,) or not np.isfinite(score).all() or base not in (0, 1, 2):
        raise ValueError(
            "expected four predicted outcomes and a previous single choice"
        )
    # The additive selector predicts the result of using both as s1+s2-s0.
    # Use the same network and estimates as joint for each isolated correction.
    additive = int(score[1] > score[0]) + 2 * int(score[2] > score[0])
    single = int(score[:3].argmax())
    joint = int(score.argmax())
    guarded = joint if score[joint] > score[base] + margin else int(base)
    return {
        "old": int(base),
        "additive": additive,
        "single": single,
        "joint": joint,
        "calibrated": guarded,
    }


def fit(folder):
    train, cal = (dataset(folder, k) for k in STAGES[:2])
    assert not set(train["seed"]) & set(cal["seed"])
    test = {c[0] for c, _ in starts(folder, "assessment")}
    assert not (set(train["seed"]) | set(cal["seed"])) & test
    y = train["y"]
    model = forest(train["x"], y @ [0.5, 0.5, -1, -1, -1, 0], trees=32, depth=6, leaf=6)
    scores = infer(model, cal["x"])
    base, Y = cal["base"], cal["y"]
    grid = []
    for m in (0, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.5, 5.0):
        pick = np.array(
            [choices(p, k, m)["calibrated"] for p, k in zip(scores, base, strict=True)]
        )
        n = Y[np.arange(len(pick)), pick].sum(0)
        grid.append(
            {
                "margin": m,
                "changed": int(sum(base != pick)),
                "ok": int(n[0]),
                "three": int(n[1]),
                "invalid": int(n[2]),
                "unknown": int(n[3]),
                "any_limit": int(n[4]),
                "limit": int(n[5]),
            }
        )
    before = grid[-1]
    assert not before["changed"]
    best = max(
        (
            a
            for a in grid
            if a["ok"] >= before["ok"]
            and all(
                a[f] <= before[f] for f in ("invalid", "unknown", "any_limit", "limit")
            )
        ),
        key=lambda a: (a["three"], a["ok"], -a["changed"], a["margin"]),
    )
    out = {
        "protocol": PROTOCOL,
        "practice": len(y),
        "calibration": len(Y),
        "grid": grid,
        "best": best,
        "model": model,
    }
    print("practice", len(y), "calibration", len(Y), before, "selected", best)
    path = folder / "pair.json"
    text = json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n"
    if path.exists():
        assert path.read_text() == text
    else:
        path.write_text(text)


@lru_cache
def policy(folder):
    spec = json.loads((folder / "pair.json").read_text())
    assert spec["protocol"] == json.loads(json.dumps(PROTOCOL))
    return spec


def decide(spec, x):
    base = proposals(x[-len(BANK) :])[2]
    scores = infer(spec["model"], x)
    return choices(scores, base, spec["best"]["margin"])


def describe(folder):
    d = dataset(folder, "assessment")
    spec = policy(folder)
    assignments = [decide(spec, x) for x in d["x"]]
    assert all(list(a) == PROTOCOL["methods"] for a in assignments)
    np.testing.assert_array_equal([a["old"] for a in assignments], d["base"])
    census = rows(folder, "pair_assessment.csv")
    summaries, effects, examples = [], [], []
    for sub in (1, 2, 4):
        all_rows = [r for r in census if int(r["sub"]) == sub]
        no_change = [r for r in all_rows if not r["x"]]
        mask = d["sub"] == sub
        y = d["y"][mask]
        seed = d["seed"][mask]
        n = len(y)
        assert n + len(no_change) == len(all_rows)
        decisions = {
            k: np.array([a[k] for a in assignments])[mask] for k in PROTOCOL["methods"]
        }
        for j in range(n):
            examples.append(
                dict(
                    seed=int(seed[j]),
                    sub=sub,
                    **{k: int(v[j]) for k, v in decisions.items()},
                )
            )
        for name, action in decisions.items():
            b = y[np.arange(n), action]
            ok, three, invalid, unknown, any_limit, limit = map(int, b.sum(0))
            rec = dict(
                sub=sub,
                method=name,
                starts=len(all_rows),
                regrips=sum(r["regrip"] == "1" for r in all_rows),
                n=n,
                ok=ok,
                three=three,
                invalid=invalid,
                unknown=unknown,
                limit=limit,
                any_limit=any_limit,
                group_ok=ok + sum(r["ok"] == "1" for r in no_change),
                group_unknown=unknown
                + sum(r["outcome"] == "unknown" for r in no_change),
                group_invalid=invalid + sum(r["restored"] == "0" for r in no_change),
                group_limit=limit + sum(r["safe"] == "0" for r in no_change),
                **{k: int(sum(action == i)) for i, k in enumerate(TREATMENTS)},
            )
            for ref in ("old", "additive", "single"):
                q = y[np.arange(n), decisions[ref]]
                rec[ref + "_changed"] = int(sum(action != decisions[ref]))
                for pos, key in enumerate(("ok", "three")):
                    w, l, p = difference(b[:, pos], q[:, pos])
                    rec.update(
                        {
                            f"{ref}_{key}_gain": w,
                            f"{ref}_{key}_loss": l,
                            f"{ref}_{key}_p": p,
                        }
                    )
            summaries.append(rec)
        for j, key in enumerate(("ok", "three")):
            x = y[:, :, j]
            a, b, c, e = x.T.astype(bool)
            patterns = {
                "both_singles": b & c,
                "lost_on_combination": b & c & ~e,
                "only_both": ~a & ~b & ~c & e,
                "both_help_then_fail": ~a & b & c & ~e,
                "index_effect_reverses": (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1]) < 0,
                "thumb_effect_reverses": (x[:, 1] - x[:, 0]) * (x[:, 3] - x[:, 2]) < 0,
                "any_option": a | b | c | e,
                "none_works": ~(a | b | c | e),
            }
            rec = dict(
                sub=sub,
                label=key,
                n=n,
                **{k: int(x[:, i].sum()) for i, k in enumerate(TREATMENTS)},
            )
            for k, v in patterns.items():
                rec[k] = int(v.sum())
                rec[k + "_first"] = int(seed[v][0]) if v.any() else ""
            effects.append(rec)
    return summaries, effects, examples


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("stages", nargs="*", choices=STAGES)
    p.add_argument("--collect", action="store_true")
    p.add_argument("--grid", action="store_true")
    p.add_argument("--fit", action="store_true")
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    if (args.collect or args.grid) != bool(args.stages):
        p.error("specify stages for --collect or --grid")
    for stage in args.stages:
        if stage == "assessment":
            policy(args.folder)
        if args.collect:
            collect(args.folder, stage, args.jobs)
        if args.grid:
            grid(args.folder, stage, args.jobs)
    if args.fit:
        fit(args.folder)
    if not args.stages and not args.fit:
        for name, result in zip(
            ("summary", "effects", "choices"), describe(args.folder), strict=True
        ):
            write_csv(args.folder / f"pair_{name}.csv", result)
