"""Channel faults, visual occlusion and independent variations of the free drop."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from magic_model import OUT
from magic_record import physical
from palm_drop import NAME, TICKS, VERIFY, decide, perform
from wrist_coin import locate, phase

PATH = OUT / "palm_trials.json"


def cases():
    yield "nominal", {}
    yield "4k", {"dt": 0.00025}
    yield "16k", {"dt": 0.0000625}
    for mu in (
        0.16,
        0.22,
        0.28,
        0.34,
        0.4,
        0.46,
        0.52,
        0.58,
        0.64,
        0.70,
        0.76,
        0.82,
        0.88,
        0.94,
        1.0,
    ):
        yield "mu" + str(mu), {"mu": mu}
    for mass in (5, 6, 7, 8, 9, 10, 11):
        yield "g" + str(mass), {"mass": mass * 0.001}
    for angle in (4.0, 7.0, 11.0, 14.0, 19.0):
        yield "deg" + str(angle), {"angle": angle}
    for preload in (0.24, 0.32, 0.48, 0.56):
        yield "n" + str(preload), {"preload": preload}
    yield "missing", {"missing": 3210}


def experiment(job):
    title, config, wide = job
    row = {"name": title, "config": config}
    try:
        v, r, stats, extra = perform(
            wide=wide, score_images=False, inspect=False, **config
        )
    except ValueError as exc:
        if "Initial optical check failed" not in str(exc):
            raise
        row["status"] = "no release"
    else:
        check = physical(v, r)
        flag = stats["decision"]["open_ms"] is not None
        dt = v.opt.timestep
        w = round(0.001 / dt)
        support = r["normal_n"][:, 0, 0]
        before = r["local"][w * (VERIFY - 300) : w * VERIFY, 22:25] * 1000.0
        center = before[-1]
        spread = float(np.max(np.linalg.norm(before - center, axis=1)))
        supported = float(np.mean(support[w * (VERIFY - 300) : w * VERIFY] > 0.003))
        valid = bool(
            supported > 0.90
            and 17.0 < center[0] < 26.0
            and abs(center[1]) < 21.0
            and 44.0 < center[2] < 91.0
            and spread < 0.2
        )
        row.update(
            status="opened" if flag else "withheld",
            decision=stats["decision"],
            stable_before_open=valid,
            palm_share=supported,
            position_mm=center.tolist(),
            drift_mm=spread,
            end_mm=(r["local"][-1, 22:25] * 1e3).tolist(),
            touches=stats["rack_contact_steps"],
            wrist_touches=stats["bracket_contact_steps"],
            success=stats["passed"] and check["actuator_checks"],
            actuator_checks=check["actuator_checks"],
            state_sha256=check["state_sha256"],
            counts=extra["beam_counts"].tolist(),
        )
    print(
        title,
        row["status"],
        row.get("stable_before_open"),
        row.get("success"),
        row.get("touches"),
        flush=True,
    )
    return row


def decide_counts(counts):
    return decide(dict(zip(TICKS, counts, strict=True)))


def faults(src):
    data = src["beam_counts"].copy()
    assert decide_counts(data)["open_ms"]
    faults = {}

    def trial(key, values):
        v = decide_counts(values)
        faults[key] = v

    t = np.asarray(TICKS)
    trial("empty", np.zeros_like(data))
    trial("blocked", np.full_like(data, 5))
    for i in range(3):
        for value in (0, 5):
            x = data.copy()
            x[:, i] = value
            trial(f"stuck_{i}_{value}", x)
    for name, when, values in (
        ("slid_away", t >= 3010, [0, 0, 0]),
        ("one_edge", t >= 3150, [0, 5, 0]),
        ("last_sample", t == VERIFY, [0, 0, 0]),
        ("too_high", t >= 1500, [5, 5, 5]),
        ("partial", t >= 3360, [3, 4, 0]),
        ("wrong_order", t == 1380, [0, 5, 0]),
        ("flat_no_fall", t >= 1392, [5, 5, 0]),
    ):
        x = data.copy()
        x[when] = values
        trial(name, x)
    assert all(v["open_ms"] is None for v in faults.values())
    gaps = []
    for k in TICKS:
        samples = dict(zip(TICKS, data, strict=True))
        del samples[k]
        if decide(samples)["open_ms"] is not None:
            gaps.append(k)
    assert not gaps
    # A different object or a post-impact frozen sensor can imitate the same
    # occupied silhouette. Demonstrate the ambiguity rather than claiming ID.
    spoof = data.copy()
    spoof[t >= 1800] = [5, 5, 0]
    repeated = decide_counts(spoof)
    assert repeated["open_ms"]
    return {
        "negatives": faults,
        "missing_samples_refused": len(TICKS),
        "unobservable_stuck_after_landing": repeated,
    }


def check(rows=None, *, wide=False):
    name = "widedrop" if wide else NAME
    path = OUT / "palm_wide_trials.json" if wide else PATH
    stored = None
    if rows is None:
        stored = json.loads(path.read_text())
        rows = stored["cases"]
    with np.load(OUT / (name + ".npz")) as src:
        np.testing.assert_array_equal(TICKS, src["beam_ms"])
        np.testing.assert_array_equal(rows[0]["counts"], src["beam_counts"])
        tests = faults(src)
        moments = sorted(
            int(k[6:])
            for k in src.files
            if k.startswith("wrist_") and 2300 <= int(k[6:]) <= VERIFY
        )
        assert len(moments) >= 9
        assert all(phase(locate(src[f"wrist_{t}"])) == "unknown" for t in moments)
    assert (
        rows[0]["state_sha256"]
        == json.loads((OUT / (name + ".json")).read_text())["state_sha256"]
    )
    assert rows[-1]["status"] == "withheld"
    for (title, options), row in zip(cases(), rows, strict=True):
        assert (row["name"], row["config"]) == (title, options)
        if "decision" in row:
            events = dict(zip(TICKS, row["counts"], strict=True))
            events.pop(options.get("missing"), None)
            assert decide(events) | {"released": True} == row["decision"]
    released = [r for r in rows if "decision" in r and r["name"] != "missing"]
    yes = [r for r in released if r["status"] == "opened"]
    no = [r for r in released if r["status"] == "withheld"]
    counts = {
        "varied": len(rows) - 1,
        "release": len(released),
        "open": len(yes),
        "unstable_open": sum(not r["stable_before_open"] for r in yes),
        "stable_withheld": sum(r["stable_before_open"] for r in no),
        "unstable_withheld": sum(not r["stable_before_open"] for r in no),
        "rig_contact": sum(r["touches"] + r["wrist_touches"] > 0 for r in released),
        "strict_complete": sum(r["success"] for r in yes),
    }
    print(counts)
    results = {
        "origin": "simulation",
        "outcomes": counts,
        "tests": tests,
        "wrist_unresolved_ms": moments,
        "cases": rows,
    }
    if stored is not None:
        assert results == stored
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--wide", action="store_true")
    args = parser.parse_args()
    target = OUT / "palm_wide_trials.json" if args.wide else PATH
    if args.check:
        check(wide=args.wide)
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            runs = list(pool.map(experiment, [(*c, args.wide) for c in cases()]))
        doc = check(runs, wide=args.wide)
        target.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
