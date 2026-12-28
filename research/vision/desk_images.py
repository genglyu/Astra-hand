"""Compare two archived camera streams. Never generate model inputs from q.

Only frames with the same exposure, crop or receiving hand, and axial order
are paired. The stricter subset also requires identical trajectory prefixes
and station commands. A late mismatch can include physical state drift.
"""

import hashlib
from collections import defaultdict

import numpy as np
from desk_score import rounded
from desk_signals import capture_name


def prefix(x, y):
    limit = min(len(x), len(y))
    changed = np.flatnonzero(np.any(x[:limit] != y[:limit], 1))
    return int(changed[0]) if len(changed) else limit


def sha256(x):
    return hashlib.sha256(
        np.ascontiguousarray(x, dtype="<f8").view(np.uint8)
    ).hexdigest()


def verify_prefix(stream, audit):
    if audit is None:
        return
    t = audit["prefix_ms"]
    assert sha256(stream["u"][:t]) == audit["motor_sha256"]
    assert sha256(stream["q"][: t + 1]) == audit["position_sha256"]


def image_keys(z, key):
    if key == "rgb":
        ticks = [(int(t),) for t in z["camera_t"]]
        reference = [None] * len(ticks)
    elif key == "roi":
        ticks = [tuple(map(int, x)) for x in z["windows"]]
        reference = [None] * len(ticks)
    else:
        ts = z["close_t"]
        if not len(ts):
            return {}
        hand = z["handoffs"]
        i = np.searchsorted(hand[:, 0], ts, side="right") - 1
        assert (i >= 0).all()
        reference = hand[i, 3:]
        ticks = [
            (int(t), int(h[1]), int(h[2])) for t, h in zip(ts, hand[i], strict=True)
        ]
    assert len(ticks) == len(set(ticks))
    return {key: (i, reference[i]) for i, key in enumerate(ticks)}


def detector(a, b, key):
    if key == "close_rgb":
        va = np.isfinite(a).all()
        vb = np.isfinite(b).all()
        error = np.linalg.norm(a - b, axis=1).max() if va and vb else None
        return int(va), int(vb), int(va != vb), error
    # On the desk and approach cameras a detection is an individual ring.
    va = np.isfinite(a).all(1)
    vb = np.isfinite(b).all(1)
    joint = va & vb
    gap = np.linalg.norm(a[joint, :2] - b[joint, :2], axis=1)
    return (
        int(va.sum()),
        int(vb.sum()),
        int((va != vb).sum()),
        gap.max() if gap.size else None,
    )


def compare_frame(x, y, a, b, key):
    delta = np.abs(x.astype(np.int16) - y)
    na, nb, flags, err = detector(a, b, key)
    return {
        "mae": float(delta.mean()),
        "changed_pixel_fraction": float((delta.max(axis=-1) > 0).mean()),
        "exact": int(not delta.any()),
        "original_seen": na,
        "mesa_seen": nb,
        "visibility_changes": flags,
        "coordinates_changed": int(
            not np.array_equal(a[..., :2], b[..., :2], equal_nan=True)
        ),
        "max_joint_px": None if err is None else float(err),
    }


def statistics(values):
    fields = (
        "exact",
        "original_seen",
        "mesa_seen",
        "visibility_changes",
        "coordinates_changed",
    )
    item = {
        "n": len(values),
        **{field: sum(v[field] for v in values) for field in fields},
    }
    joint = [v["max_joint_px"] for v in values if v["max_joint_px"] is not None]
    item.update(
        mae=rounded(np.mean([v["mae"] for v in values])) if values else None,
        changed_pixel_fraction=rounded(
            np.mean([v["changed_pixel_fraction"] for v in values])
        )
        if values
        else None,
        both_seen=len(joint),
        max_joint_px=rounded(max(joint)) if joint else None,
    )
    return item


def raw_comparison(original, other, rows, recordings):
    archive = capture_name(rows[0]["case"])
    assert archive == capture_name(rows[1]["case"])
    with np.load(original / archive) as before, np.load(other / archive) as after:
        a, b = ({"q": p["q"], "u": p["u"]} for p in (before, after))
        for row, trace in zip(rows, (a, b), strict=True):
            assert len(trace["u"]) == row["elapsed_ms"]
            verify_prefix(trace, row.get("landing_audit"))
        motor = prefix(a["u"], b["u"])
        state = prefix(a["q"], b["q"])
        fields = {
            "id": rows[0]["id"],
            "archive": archive,
            "same_motor_ticks": motor,
            "same_states": state,
            "original_duration": len(a["u"]),
            "mesa_duration": len(b["u"]),
        }
        for key, channel in (
            ("rgb", "patches"),
            ("roi", "live"),
            ("close_rgb", "ends_px"),
        ):
            left, right = image_keys(before, key), image_keys(after, key)
            first, second = before[key], after[key]
            assert len(left) == len(first) and len(right) == len(second)
            v, w = before[channel], after[channel]
            shared = sorted(left.keys() & right.keys())
            fields[key + "_original"] = len(left)
            fields[key + "_mesa"] = len(right)
            common = []
            same = []
            for stamp in shared:
                i, station_a = left[stamp]
                j, station_b = right[stamp]
                item = compare_frame(first[i], second[j], v[i], w[j], key)
                common.append(item)
                if stamp[0] < state and np.array_equal(station_a, station_b):
                    same.append(item)
            for name, entries in (("matched", common), ("identical_state", same)):
                stats = statistics(entries)
                fields.update(
                    {key + "_" + name + "_" + k: value for k, value in stats.items()}
                )
                recordings[(key, name)].extend(entries)
    return fields


def inspect(original, other, pairs):
    recordings = defaultdict(list)
    traces = []
    for rows in pairs:
        if not (original / capture_name(rows[0]["case"])).exists():
            continue
        traces.append(raw_comparison(original, other, rows, recordings))
    summary = {"raw_pairs": len(traces)}
    for key in ("rgb", "roi", "close_rgb"):
        summary[key] = {
            "original": sum(r[key + "_original"] for r in traces),
            "mesa": sum(r[key + "_mesa"] for r in traces),
            "matched": statistics(recordings[(key, "matched")]),
            "identical_state": statistics(recordings[(key, "identical_state")]),
        }
    return summary, traces
