"""Paired audit of the first probe, using logged sensor samples after testing."""

import numpy as np
from pass_load import LoadController, linear
from pass_load_fit import ACTOR, MODEL, metrics, sha
from pass_policy import MEASURE, OBSERVE, PROBE
from pass_samples import PHOTOS, TIMES
from pen_condition import Controller
from pen_response import pre

CLOCK = np.searchsorted(TIMES, MEASURE - PROBE)
IMAGES = np.searchsorted(PHOTOS, np.array(OBSERVE) - PROBE)


def read_probe(folder, row):
    spin = next((e for e in row["events"] if e["state"] == "spin"), None)
    if spin is None or "before" not in spin:
        return None
    assert spin["probe_ms"] == PROBE
    path = folder / "samples" / f"{row['id']:05d}_0.npz"
    with np.load(path, allow_pickle=False) as z:
        assert int(z["sign"]) == spin["direction"] and int(z["side"]) == spin["side"]
        np.testing.assert_array_equal(z["estimates"][0], spin["before"])
        q = z["q"][CLOCK].astype(float)
        p = z["px"][IMAGES].astype(float)
        assert int(np.isfinite(p).all((1, 2)).sum()) == spin["probe_valid"]
    return spin, p, q


def directional(t, y, valid, ok):
    result = {}
    for label, sel in (("all", np.ones(len(t), bool)), ("missing", valid < 2)):
        result[label] = {}
        for sign, subset in (
            ("both_signs", sel),
            ("minus", sel & (t < 0)),
            ("plus", sel & (t > 0)),
        ):
            score = metrics(t[subset], y[subset])
            score["success"] = int(ok[subset].sum())
            result[label][sign] = score
    return result


def evaluate(root, baseline, candidate):
    np.testing.assert_array_equal(TIMES[CLOCK], MEASURE - PROBE)
    np.testing.assert_array_equal(PHOTOS[IMAGES], np.array(OBSERVE) - PROBE)
    actor = dict(np.load(ACTOR, allow_pickle=False))
    net = actor | dict(np.load(MODEL, allow_pickle=False))
    sel = []
    traces = set()
    error = []
    raw_sensors = []
    for a, b in zip(baseline, candidate, strict=True):
        assert a["case"] == b["case"] and a["id"] == b["id"]
        old, new = read_probe(root / "default", a), read_probe(root / "fused", b)
        if old is None or new is None:
            assert old is None and new is None
            continue
        s, p, q = old
        r, p2, q2 = new
        assert (s["t"], s["direction"], s["side"]) == (
            r["t"],
            r["direction"],
            r["side"],
        )
        np.testing.assert_array_equal(p, p2)
        np.testing.assert_array_equal(q, q2)
        np.testing.assert_array_equal(a["spin"][0]["start"], b["spin"][0]["start"])
        traces.add(q.tobytes())
        before = np.asarray(s["before"])
        after = np.asarray(r["before"])
        np.testing.assert_array_equal(before[[0, 2, 3]], after[[0, 2, 3]])
        if s["probe_valid"] >= 2:
            np.testing.assert_array_equal(before, after)
        else:
            assert before[1] == 0.0
        # Archived samples are float32. The physical controller reads float64.
        for controller, original in (
            (Controller(actor), before),
            (LoadController(net), after),
        ):
            observed = controller.probe(p, q, extracted=True)
            error.append(float(np.abs(observed - original).max()))
        raw_sensors.append((p, q, s["direction"]))
        sel.append(
            (
                a["case"]["z"][1],
                s["probe_valid"],
                s["direction"] * before[1],
                s["direction"] * after[1],
                a["success"],
                b["success"],
            )
        )
    assert len(sel) == len(traces) > 0
    assert max(error) < 1e-3
    t, count, y, z, old, new = np.array(sel).T
    used = y != z
    p, q, sign = (np.stack(x) for x in zip(*raw_sensors, strict=True))
    missing = count < 2
    raw = pre(actor, p, q)[:, 1] * sign
    ridge = linear(net, q) * sign
    result = {
        "diagnostic_only_missing": {
            "raw_network": metrics(t[missing], raw[missing]),
            "linear": metrics(t[missing], ridge[missing]),
        },
        "n": len(baseline),
        "paired_samples": len(sel),
        "no_sample": len(baseline) - len(sel),
        "same_pose_angles_and_pixels": len(traces),
        "float32_descriptor_max_abs": max(error),
        "model_sha256": sha(MODEL),
        "default": directional(t, y, count, old),
        "fused": directional(t, z, count, new),
        "changed_first_probes": int(used.sum()),
        "changed_success": [int(x[used].sum()) for x in (old, new)],
        "unchanged_success": [int(x[~used].sum()) for x in (old, new)],
    }
    return result
