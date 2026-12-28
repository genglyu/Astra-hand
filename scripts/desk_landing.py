"""Scoring only, after the final packet. No observation enters the controller."""

import hashlib

import numpy as np
from pen_policy import END
from pick_world import NQ
from table_vision import DECK


def verified_holds(row, q, hits):
    """Apply the original 300 ms physical pickup test to every declared hold."""
    results = []
    for event in row["events"]:
        if event["state"] != "held":
            continue
        t = event["t"]
        if t < 300:
            continue
        side = int(event["hand"] == "left")
        xyz = q[t - 300 : t + 1, NQ : NQ + 3] * 1000
        quat = q[t - 300 : t + 1, NQ + 3 : NQ + 7]
        height = xyz[:, 2].min() - 1000 * DECK - 6
        pads = hits[t - 300 : t, side]
        supported = ((pads & 1) > 0) & ((pads & 6) > 0)
        span = np.linalg.norm(np.ptp(xyz, axis=0))
        axis_z = abs(1 - 2 * (quat[:, 1] ** 2 + quat[:, 2] ** 2))
        tilt = np.rad2deg(np.arcsin(axis_z.clip(0, 1))).max()
        if height > 70 and supported.mean() > 0.9 and span < 4 and tilt < 12:
            results.append(t)
    return results


def returns(height, pad, touch, placed):
    """Confirm a return only after a supported lift, a gap and contact or descent.

    Input index i describes the END of physical millisecond i + 1. A confirmed
    return on a table or below its plane is counted once even through bounces.
    """
    contact = touch | (height < 0)
    high = pad & ~contact & (height >= 36)
    first = np.flatnonzero(contact & ~np.r_[False, contact[:-1]])
    prev = 0
    falls = []
    for i in first:
        up = np.flatnonzero(high[prev:i])
        if len(up):
            last = prev + int(up[-1])
            # Demand ten consecutive empty 1 ms records immediately before
            # the first physical contact, excluding gentle put-downs.
            if (
                i - last > 10
                and not pad[i - 10 : i].any()
                and not any(a <= i + 1 <= b for a, b in placed)
            ):
                falls.append(int(i + 1))
        prev = int(i + 1)
    return falls


def digest(a):
    return hashlib.sha256(
        np.ascontiguousarray(a, dtype="<f8").view(np.uint8)
    ).hexdigest()


def score(row, q, u, hits, depth):
    """Two signatures allow paired checks before any stop decision takes effect."""
    q, u, hits, depth = map(np.asarray, (q, u, hits, depth))
    t = row["elapsed_ms"]
    assert len(q) == t + 1 and len(hits) == len(depth) == len(u) == t
    assert hits.shape == (t, 2) and depth.shape == (t, 4)
    events = row["events"]
    # A planned put-down can precede final settling by a few milliseconds.
    placed = [
        (e["t"], events[i + 1]["t"] + 100)
        for i, e in enumerate(events)
        if e["state"] == "place" and e.get("lost") is False
    ]
    height = 1000 * (q[1:, NQ + 2] - DECK)
    falls = returns(height, hits.any(1), depth[:, 0] > 0, placed)
    holds = verified_holds(row, q, hits)
    claims = [e["t"] for e in events if e["state"] == "held"]
    if claims:
        assert (claims[-1] in holds) == row["held"]
    prefix = next(
        (
            e["t"] + e["probe_ms"] + END
            for e in events
            if e["state"] == "spin"
            and e.get("retained")
            and e.get("forecast", {}).get("approved")
        ),
        t,
    )
    assert 0 < prefix <= t
    return {
        "drops_ms": falls,
        "verified_holds_ms": holds,
        "prefix_ms": prefix,
        "motor_sha256": digest(u[:prefix]),
        "position_sha256": digest(q[: prefix + 1]),
    }


def logged_score(row, audit):
    return score(row, audit.q, audit.u, audit.hits, audit.depth)


def verify(row, folder):
    """Recompute full landing history for every stored raw motor trace."""
    c = row["case"]
    archive = folder / f"{c['group']}_{c['pair']}_{c['sign']:+d}.npz"
    evidence = row["landing_audit"]
    assert 0 < evidence["prefix_ms"] <= row["elapsed_ms"]
    for key in ("drops_ms", "verified_holds_ms"):
        xs = evidence[key]
        assert xs == sorted(set(xs)) and all(0 < x <= row["elapsed_ms"] for x in xs)
    if archive.exists():
        with np.load(archive, allow_pickle=False) as data:
            assert evidence == score(
                row, data["q"], data["u"], data["hits"], data["depth"]
            )


def compact(row):
    s = row.get("landing_audit")
    if not s:
        return dict.fromkeys(
            (
                "drops_ms",
                "verified_holds_ms",
                "recovered_drop",
                "last_drop_unrecovered",
                "decision_prefix_ms",
                "motor_prefix_sha256",
                "position_prefix_sha256",
            )
        )
    xs, ys = s["drops_ms"], s["verified_holds_ms"]
    last = max(ys, default=0)
    return {
        "drops_ms": "|".join(map(str, xs)),
        "verified_holds_ms": "|".join(map(str, ys)),
        "recovered_drop": int(any(x < last for x in xs)),
        "last_drop_unrecovered": int(any(x > last for x in xs)),
        "decision_prefix_ms": s["prefix_ms"],
        "motor_prefix_sha256": s["motor_sha256"],
        "position_prefix_sha256": s["position_sha256"],
    }


def statistics(rows):
    entries = [compact(r) for r in rows]
    data = list(zip(rows, entries, strict=True))
    return {
        "returned": sum(bool(d["drops_ms"]) for d in entries),
        "recovered": sum(d["recovered_drop"] for d in entries),
        "unrecovered_last": sum(d["last_drop_unrecovered"] for d in entries),
        "drop_failure": sum(not r["success"] and bool(d["drops_ms"]) for r, d in data),
        "recovered_and_passed": sum(
            r["success"] and bool(d["recovered_drop"]) for r, d in data
        ),
        "recovered_and_confirmed": sum(
            r["confirmed_success"] and bool(d["recovered_drop"]) for r, d in data
        ),
    }


def paired_checks(planned, sensor):
    assert [r["case"] for r in planned] == [r["case"] for r in sensor]
    mismatch = []
    for a, b in zip(planned, sensor, strict=True):
        first = a["landing_audit"]
        second = b["landing_audit"]
        assert b["elapsed_ms"] == second["prefix_ms"]
        if any(
            first[k] != second[k]
            for k in ("prefix_ms", "motor_sha256", "position_sha256")
        ):
            mismatch.append(a["id"])
    return {
        "n": len(sensor),
        "identical_prefix": len(sensor) - len(mismatch),
        "mismatched_ids": mismatch,
    }
