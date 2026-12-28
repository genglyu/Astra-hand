"""Paired replay of causal sensors. No threshold selection on any RGB test set."""

import argparse
import csv
import json

import numpy as np
from dataset import DESK, FROZEN, NEW, REPORT, Trials, closed, desk
from observer import LEADS, STEP, STEPS, TIME, Tracker, permission, replay, retained
from pen_protocol import checksum
from turn_bank import CAMERA
from turn_sense import REVISE, decision, decode, feature, recurrence, summarize

CLOCK = TIME * STEP
MOTION = (CLOCK >= 240) & (CLOCK < 2640)
ALL_MASKS = ("natural", "gap200", "one_endpoint", "swapped", "blind_brake", "blind")


def rounded(v):
    return round(float(v), 5) if np.isfinite(v) else None


def stats(x):
    if not len(x):
        return None
    return [rounded(x.mean()), rounded(np.quantile(x, 0.9))]


def modified(px, name):
    values = px.copy()
    mask = (CAMERA >= 20) & (CAMERA < 2640) & ((CAMERA - 20) % 480 < 200)
    if name == "gap200":
        values[:, mask] = np.nan
    elif name == "one_endpoint":
        values[:, mask, 2:] = np.nan
    elif name == "swapped":
        values[:, mask] = values[:, mask][:, :, [2, 3, 0, 1]]
    elif name == "blind_brake":
        values[:, CAMERA >= 2640] = np.nan
    elif name == "blind":
        values[:] = np.nan
    elif name != "natural":
        raise ValueError(name)
    return values


def frozen(model, q, u, px, again, d):
    """Original frozen model. d is its causal actor belief, never truth_z."""
    v = np.full((len(q), STEPS, 4), np.nan, dtype="f")
    v[:, ::2] = px
    previous = np.concatenate([q[:, :1], q[:, :-1]], axis=1)
    x = feature(
        model,
        TIME,
        q,
        previous,
        u,
        v,
        d[:, (TIME >= REVISE).astype(int)],
        again[:, None],
    )
    h = np.zeros((len(q), model["wh"].shape[0]), dtype="f")
    raw = []
    for i in TIME:
        h, r = recurrence(model, h, x[:, i])
        raw.append(r)
    y = decode(model, TIME, np.stack(raw, axis=1))
    summary = summarize(y, np.isfinite(px).all(-1))
    return y, decision(model, summary)


def verify_online(model, q, u, px, again, y, approvals):
    for idx in (0, len(q) // 2, len(q) - 1):
        t = Tracker(model, bool(again[idx]))
        for i in TIME:
            kw = (
                {}
                if i % 2
                else {
                    "exposure": int(CAMERA[i // 2]),
                    "px": px[idx, i // 2].reshape(2, 2),
                }
            )
            t.update(int(CLOCK[i]), q[idx, i], u[idx, i], **kw)
        for target in ("pose", "width", "valid", "age", "properties"):
            actual = np.stack([r[target] for r in t.values])
            np.testing.assert_allclose(actual, y[target][idx], atol=0.0003, rtol=2.0e-5)
        assert t.report()["approved"] == bool(approvals[idx])


def first_stop(data, approved):
    """First approval per placement. Preserve all blank and failed prefixes."""
    m = data.scatter(approved)
    keep = m & (np.cumsum(m, axis=1) == 1)
    has = keep.any(1)
    local = data.scatter(data.local)
    qualified = data.scatter(data.qualified)
    physical = (keep & local).any(1)
    success = (keep & qualified).any(1)
    count = int(has.sum())
    executed = data.scatter(np.ones(len(data.ids), bool))
    rounds = np.where(has, keep.argmax(1) + 1, executed.sum(1))
    result = {
        "called": count,
        "no_call": int((~has).sum()),
        "correct_local": int(physical.sum()),
        "false_local": int((has & ~physical).sum()),
        "failed_prefix_only": int((physical & ~success).sum()),
        "correct_full": int(success.sum()),
        "false_full": int((has & ~success).sum()),
        "missed_local": int((local.any(1) & ~physical).sum()),
        "missed_full": int((qualified.any(1) & ~success).sum()),
        "both_full": int(success[data.pairs].all(1).sum()),
        "stopped_round": keep.sum(0).tolist(),
        "rounds_executed": int(rounds.sum()),
        "precision_local": rounded(physical.sum() / count) if count else None,
        "precision_full": rounded(success.sum() / count) if count else None,
    }
    return result, keep, success, has & ~physical


def motion_error(prediction, target):
    mm = np.linalg.norm(prediction[..., :3] - target[..., :3], axis=-1)
    dot = (prediction[..., 3:6] * target[..., 3:6]).sum(-1)
    angle = np.rad2deg(np.arccos(np.clip(dot, -1, 1)))
    return mm, angle


def by_placement(data, values, mask):
    total = np.bincount(data.ids, (values * mask).sum(1), minlength=data.n)
    n = np.bincount(data.ids, mask.sum(1), minlength=data.n)
    return np.divide(total, n, out=np.full_like(total, np.nan), where=n > 0)


def observation_metrics(data, new, old, lead, detail):
    j = LEADS.index(lead)
    idx = TIME + lead // STEP - 1
    good = (CLOCK + lead <= 2640) & MOTION
    label = data.data["pose"][:, idx[good]]
    near = data.data["near"][:, idx[good]]
    pred = new["pose"][:, good, j]
    distance, angle = motion_error(pred, label)
    age = new["age"][:, good]
    widths = new["width"][:, good, j]
    # Fixed task-specific reliability limits. Frames above them remain in
    # overall error and failure counts, including all estimates after loss.
    confident = (age <= 260) & (widths[..., 0] <= 15) & (widths[..., 1] <= 20)
    result = {}
    zones = {
        "near": near,
        "missing_3": near & (age >= 140),
        "confident": near & confident,
    }
    if detail:
        zones.update(
            short_gap=near & (age < 140) & (age > 40), recent=near & (age <= 40)
        )
    if lead == 20:
        old_mm, old_deg = motion_error(old[:, good, :6], label)
    for name, mask in zones.items():
        r = {
            "placements": int(np.any(data.scatter(mask.any(1)), 1).sum()),
            "windows": int(mask.sum()),
            "center_mm": stats(distance[mask]),
            "axis_deg": stats(angle[mask]),
            "reversed_windows": int(((angle > 90) & mask).sum()),
            "reversed_placements": int(
                data.scatter(((angle > 90) & mask).any(1)).any(1).sum()
            ),
        }
        if mask.any():
            r.update(
                within_width=[
                    rounded((distance[mask] <= widths[..., 0][mask]).mean()),
                    rounded((angle[mask] <= widths[..., 1][mask]).mean()),
                ],
                mean_width=np.round(widths[mask].mean(0), 4).tolist(),
            )
        if lead == 20:
            r["frozen_center_mm"] = stats(old_mm[mask])
            r["frozen_axis_deg"] = stats(old_deg[mask])
            r["frozen_reversed_windows"] = int(((old_deg > 90) & mask).sum())
            if detail and mask.any():
                for key, delta in (
                    ("center", distance - old_mm),
                    ("axis", angle - old_deg),
                ):
                    placement = by_placement(data, delta, mask)
                    r[key + "_paired_delta"] = [
                        rounded(np.nanmean(placement)),
                        *data.interval(placement),
                    ]
        result[name] = r
    away = ~near
    result["away"] = {
        "windows": int(away.sum()),
        "reversed_windows": int(((angle > 90) & away).sum()),
        "placements": int(data.scatter(away.any(1)).any(1).sum()),
        "confident_windows": int((confident & away).sum()),
        "confident_reversed": int(((angle > 90) & confident & away).sum()),
        "axis_deg": stats(angle[away]),
        "center_mm": stats(distance[away]),
    }
    return result


def belief(data, new):
    """One first attempt per placement, never every retry of the same pen."""
    first = data.index == 0
    actual = data.z[first]
    ids = data.ids[first]
    a = data.data["d"][first]
    prop = new["properties"][first]
    readings = {"actor_probe": a[:, 0, :3], "actor_720": a[:, 1, :3]}
    for t in (240, 720, 3340):
        readings[f"observer_{t}"] = prop[:, t // STEP][:, [1, 0, 2]]
    result = {}
    for g in ("all", "opposite", "mixed", "stress"):
        mask = data.groups[ids] == g if g != "all" else np.ones(len(ids), bool)
        if not mask.any():
            continue
        table = {}
        for name, value in readings.items():
            sign = actual[:, 1] * value[:, 1]
            correct = mask & (sign > 0)
            call = mask & (abs(value[:, 1]) >= 6)
            full = np.zeros(data.n, bool)
            full[ids] = correct & call
            table[name] = {
                "available": int(mask.sum()),
                "sign_correct": int(correct.sum()),
                "wrong_sign": int((mask & (sign < 0)).sum()),
                "zero": int((mask & (sign == 0)).sum()),
                "reported_6mm": int(call.sum()),
                "wrong_6mm": int((call & ~correct).sum()),
                "both_right_6mm": int(full[data.pairs].all(1).sum()),
                "mae_g_mm_mu": np.round(
                    abs(actual[mask] - value[mask]).mean(0), 5
                ).tolist(),
            }
        result[g] = table
    return result


def initial(data):
    attempts = data.scatter(np.ones(len(data.ids), bool))
    good = data.scatter(data.qualified)
    return {
        "placements": data.n,
        "pairs": len(data.pairs),
        "rounds": len(data.ids),
        "no_complete_round": int((~attempts.any(1)).sum()),
        "successful_local_rounds": int(data.local.sum()),
        "any_local": int(data.scatter(data.local).any(1).sum()),
        "any_full": int(good.any(1).sum()),
        "within_full": np.logical_or.accumulate(good, axis=1).sum(0).tolist(),
    }


def compare(data: Trials, model, prior, name, details, trace, failures):
    q, u, px, again, d = [data.data[k] for k in ("q", "u", "px", "repeat", "d")]
    mask = name if data.previous is not None else "natural"
    v = modified(px, mask)
    old, ok = frozen(prior, q, u, v, again, d)
    new = replay(model, q, u, v, again)
    permit = permission(model, new, q, u)
    if details:
        verify_online(model, q, u, v, again, new, permit["approved"])
    old_stop = ok & retained(q, u)
    new_stop = permit["approved"]
    rules = {"frozen": old_stop, "horizons": new_stop, "agreement": old_stop & new_stop}
    if data.previous is not None and name == "natural":
        np.testing.assert_allclose(old, data.previous, atol=0.0005, rtol=0.0001)
        logged = np.array([r["logged_hold"] for r in data.records]) & ok
        np.testing.assert_array_equal(logged, [r["logged_stop"] for r in data.records])
        rules["logged_velocity"] = logged
    turns = {k: first_stop(data, values) for k, values in rules.items()}
    result = {
        "readable_frames": int(new["valid"].sum()),
        "scheduled_frames": int(v.shape[0] * v.shape[1]),
        "stop": {k: val[0] for k, val in turns.items()},
        "pose": {
            h: observation_metrics(data, new, old, h, details)
            for h in (LEADS if details else [20])
        },
    }
    if details:
        result["balance"] = belief(data, new)
        for rule, (entry, keep, success, incorrect) in turns.items():
            has = keep.any(1)
            entry["full_delta_pp"] = [
                rounded((success.sum() - turns["frozen"][2].sum()) * 100 / data.n),
                *data.interval((success.astype(float) - turns["frozen"][2]) * 100),
            ]
            entry["full_precision_interval"] = data.interval(success, has)
            entry["local_false_pairs"] = int(incorrect[data.pairs].any(1).sum())
            if not incorrect.any():
                entry["zero_pair_one_sided95"] = rounded(
                    1 - 0.05 ** (1 / len(data.pairs))
                )
            for idx in np.where(has & ~success)[0]:
                j = int(keep[idx].argmax())
                rec = data.records[
                    int(np.flatnonzero((data.ids == idx) & (data.index == j))[0])
                ]
                failures.append(
                    [
                        name,
                        rule,
                        idx,
                        data.groups[idx],
                        data.cases[idx]["pair"],
                        data.cases[idx]["sign"],
                        j + 1,
                        int(rec["prefix"]),
                        "|".join(rec["reasons"]),
                        "|".join(rec.get("upstream", {})),
                    ]
                )
        for idx, c in enumerate(data.cases):
            record = [name, idx, c["group"], c["pair"], c["sign"]]
            for values in (data.local, data.qualified, *rules.values()):
                chosen = (data.ids == idx) & values
                record.append(int(data.index[chosen][0]) + 1 if chosen.any() else 0)
            if len(rules) == 3:
                record.append("")
            trace.append(record)
    if data.previous is None:
        periods = [r for c in data.cases for r in c["rows"]]
        result["rgb_masked"] = sum(r["masked"] for r in periods)
        result["rgb_masked_and_fit"] = sum(r["accepted_masked"] for r in periods)
    print(name, result["stop"]["horizons"], result["pose"][20]["near"], flush=True)
    return result


def write_csv(name, header, rows):
    with (REPORT / name).open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(rows)


def measure(kind):
    from closed_loop import MODES

    model = dict(np.load(NEW))
    prior = dict(np.load(FROZEN))
    assert (
        checksum(NEW)
        == json.loads((REPORT / "training.json").read_text())["observer_sha256"]
    )
    result = {
        "frozen_sha256": checksum(FROZEN),
        "observer_sha256": checksum(NEW),
        "error_stats": ["mean", "p90"],
        "resampling": {"unit": "matched_scene", "replicates": 4000, "seed": 68917},
    }
    trace, failures = [], []
    if kind == "desk":
        a = desk()
        result.update(initial(a))
        result["protocol_sha256"] = checksum(DESK / "protocol.json")
        result["sample_ids_sha256"] = checksum(DESK.parent / "forecast/forecasts.npz")
        for name in ALL_MASKS:
            result[name] = compare(
                a, model, prior, name, name == "natural", trace, failures
            )
        # A masked endpoint and a full gap must leave exactly the same state.
        assert result["gap200"] == result["one_endpoint"]
    else:
        control = None
        for name in MODES:
            a = closed(name)
            r = result[name] = initial(a)
            r.update(compare(a, model, prior, name, True, trace, failures))
            passed = a.scatter(a.qualified).any(1)
            if control is None:
                control = passed.astype(float)
            delta = 100 * (passed - control)
            r["success_delta_pp"] = [rounded(delta.mean()), *a.interval(delta)]
            r["groups"] = {}
            for g in np.unique(a.groups):
                valid = a.groups == g
                cases = np.logical_or.accumulate(a.scatter(a.qualified), axis=1)
                r["groups"][g] = {
                    "placements": int(valid.sum()),
                    "within": cases[valid].sum(0).tolist(),
                    "both": int((valid & passed)[a.pairs].all(1).sum()),
                }
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / f"{kind}.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    write_csv(
        f"{kind}_placements.csv",
        "mode id group pair sign local_full_round qualified_round frozen horizons agreement logged_velocity",
        trace,
    )
    write_csv(
        f"{kind}_errors.csv",
        "mode policy id group pair sign round prefix local_failure episode_violations",
        failures,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("desk", "closed"))
    measure(p.parse_args().kind)
