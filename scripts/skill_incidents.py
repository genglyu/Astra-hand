"""Attribute every unplanned contact in the fresh three-transfer trials."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import mujoco as mj
import numpy as np
from skill_cycles import check as check_batch
from skill_cycles import compact, title
from skill_drive import Trace
from skill_entry import sha
from skill_world import OUT, Sample, build, initial


def selected(rows):
    return [
        r
        for r in rows
        if any("unexpected_contact" in f for f in r["score"]["failures"])
    ]


def zones(t, n):
    stop = t["end"] * n
    mask = np.zeros((stop, 7), dtype=bool)
    # Mirror the scoring windows from skill_exchange and skill_continue.
    mask[:, 3] = True
    mask[t.get("turn", t["end"]) * n :, 4] = True
    mask[t.get("transfer", t["end"]) * n :, 0] = True
    mask[: t.get("rim", t["end"]) * n, 5:] = True
    if "ret_wait" in t:
        mask[t["ret_wait"] * n : t.get("ret_rim", t["end"]) * n, 1:3] = True
    if "demo_align" in t:
        mask[t["ready"] * n : t.get("demo_rim", t["end"]) * n, 5:] = True
    return mask


def describe(m, pair):
    return [
        {"body": m.body(m.geom_bodyid[g]).name, "geom": m.geom(g).name} for g in pair
    ]


def inspect(root, row):
    """Replay the complete motor stream before looking up each contacting pair."""
    key = row["id"]
    stem = root / key
    r = json.loads(stem.with_suffix(".json").read_text())
    assert compact(key, r) == row
    sample = Sample(**row["sample"])
    m = build(sample, dual=True)
    n = round(0.001 / m.opt.timestep)
    t = row["times_ms"]
    s = row["score"]
    with np.load(stem.with_suffix(".npz")) as tape:
        q, u, f, h = (tape[name] for name in ("qpos", "ctrl", "force", "depth_mm"))
    assert sha(q) == s["state_sha256"] and sha(u) == s["control_sha256"]
    d = initial(m, sample, q[0, :73])
    idx = Trace(m, sample, middle=True).lookup
    mask = zones(t, n)
    totals = {name: np.zeros_like(f) for name in ("force", "depth")}
    wrench = np.zeros(6)
    events = defaultdict(list)
    for i, command in enumerate(u):
        d.ctrl[:] = command
        mj.mj_step(m, d)
        if not np.array_equal(d.qpos, q[i + 1]):
            raise AssertionError((key, i, "motor replay"))
        at_step = {}
        for j, c in enumerate(d.contact):
            a, b = map(int, c.geom)
            channel = int(idx[a, b])
            mj.mj_contactForce(m, d, j, wrench)
            depth = max(0.0, -1000 * c.dist)
            totals["force"][i, channel] += wrench[0]
            totals["depth"][i, channel] = max(totals["depth"][i, channel], depth)
            if mask[i, channel] and (depth or wrench[0]):
                k = (a, b, channel)
                prev, deep = at_step.get(k, (0, 0))
                at_step[k] = (prev + wrench[0], max(deep, depth))
        for k, (load, depth) in at_step.items():
            events[k].append((i, load, depth))
    np.testing.assert_array_equal(totals["force"], f)
    np.testing.assert_array_equal(totals["depth"], h)
    details = []
    for (a, b, channel), records in events.items():
        times, load, depth = np.array(records).T
        intervals = np.split(times, np.flatnonzero(np.diff(times) > 1) + 1)
        details.append(
            {
                "channel": channel,
                "contact": describe(m, (a, b)),
                "windows_ms": [
                    [float(a[0] / n), float((a[-1] + 1) / n)] for a in intervals
                ],
                "steps": len(times),
                "peak_n": float(load.max()),
                "peak_ms": float(times[load.argmax()] / n),
                "peak_depth_mm": float(depth.max()),
                "deepest_ms": float(times[depth.argmax()] / n),
            }
        )
    measured = f[t["proof"] * n :]
    left, right = measured[:, 5:7].min(1), measured[:, 1:3].min(1)
    wrist = []
    for phase in ("wrist", "return", "demo"):
        for frame in r["policy"].get(phase, []):
            wrist.append({k: frame[k] for k in ("stage", "ms", "used_ms")})
    print(key, details, flush=True)
    return {
        "id": key,
        "state_sha256": sha(q),
        "control_sha256": sha(u),
        "force_sha256": sha(f),
        "depth_sha256": sha(h),
        "min_support_n": float(np.maximum(left, right).min()),
        "unsupported_steps": int(np.sum(np.maximum(left, right) <= 0.02)),
        "wrist": wrist,
        "events": details,
    }


def check(data, rows):
    for incident, row in zip(data, selected(rows), strict=True):
        score = row["score"]
        assert incident["id"] == row["id"] and incident["events"]
        for name in ("state_sha256", "control_sha256", "unsupported_steps"):
            assert incident[name] == score[name]
        assert (incident["min_support_n"] <= 0.02) == (
            incident["unsupported_steps"] > 0
        )
        n = round(1000 / row["sample"]["step_us"])
        mask = zones(row["times_ms"], n)
        for frame in incident["wrist"]:
            assert row["times_ms"][frame["stage"]] <= frame["ms"]
            assert frame["ms"] + 40 <= frame["used_ms"] <= row["times_ms"]["end"]
        for event in incident["events"]:
            c = event["channel"]
            assert len(event["contact"]) == 2
            assert event["peak_depth_mm"] <= score["overlap_mm"][c]
            spans = event["windows_ms"]
            assert sum((b - a) * n for a, b in spans) == event["steps"]
            assert all(
                0 <= a < b <= row["times_ms"]["end"]
                and mask[int(n * a) : int(n * b), c].all()
                for a, b in spans
            )
            assert all(
                any(lo <= event[name] < hi for lo, hi in spans)
                for name in ("deepest_ms", "peak_ms")
            )
        print(
            "unplanned contact",
            incident["id"],
            len(incident["events"]),
            "geometry pairs",
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source", type=Path, default=OUT / title(False, True, False, "brake", True)
    )
    p.add_argument("--report", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    root = args.report or args.source / "summary"
    rows = check_batch(root, follow="brake", fusion=True, orient=True)
    path = root / "incidents.json"
    if args.check:
        check(json.loads(path.read_text()), rows)
    else:
        data = [inspect(args.source, r) for r in selected(rows)]
        check(data, rows)
        path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
