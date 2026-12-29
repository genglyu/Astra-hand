"""Offline Sampling 1 audit. No retroactive grants, receipts or measured device deadlines."""

import argparse
import json
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from thumb_relook_audit import rows
from thumb_relook_data import EARLY, LATE, LATENCY, REPORT
from thumb_relook_grasp import H
from thumb_relook_rust import limits

HERE = Path(__file__).resolve().parent
FRAMEWORK = HERE.parents[1] / "weftlark"
sys.path.insert(0, str(FRAMEWORK))
from weftlark import sampling
from weftlark.lock import Archive, Refusal, canonical, digest, parse


def contract():
    axes = [
        {
            "name": f"wave.{i}",
            "unit": "nrad",
            "min": int(lo),
            "max": int(hi),
            "initial": int(start),
            "max_step": int(step),
        }
        for i, (lo, hi, start, step) in enumerate(zip(*limits(), strict=True))
    ]
    return {
        "v": "0.2",
        "op": "configure",
        "resource": "wave.right",
        "profile": "wave.01.release.v1",
        "clock": "sim",
        "epoch": 1,
        "floor": 0,
        "context": "mujoco.3.10.0",
        "frame": "fixed.wrist",
        "mode": "position",
        "skill": "spin",
        "revision": "v2.3",
        "criterion": "thumb.release.1",
        "tick_ns": "1000000",
        "ttl_ns": "2000000",
        "axes": axes,
        "inputs": [{"name": a["name"], "unit": a["unit"]} for a in axes]
        + [{"name": k, "unit": "mN"} for k in ("thumb", "index", "middle")],
    }


def ns(t):
    return str(t * 1_000_000)


def record(row, inspection, archive):
    # The choice is made 40 ms into the current release, also when the selected
    # exposure happens at 100 ms. Zero timestamp means "skip", not a new sample.
    binding = inspection["binding"]
    start = int(row["reply"]) + int(row["regrip"]) * H
    stamp = int(row["stamp"])
    assert stamp in (0, EARLY, LATE) and int(row["launch"]) == start + 120
    take = bool(stamp)
    assert take == (row["used"] == "1")
    when = start + (stamp or EARLY)
    now = when + LATENCY
    # Accounting convention for the simulator: include one physics tick after
    # the first possible altered control. The sine pulse starts at zero.
    effect = start + (121 if stamp == LATE else 52)
    source = {
        "stream": "pen.rgb.features",
        "clock": "sim",
        "calibration": binding["artifacts"]["calibration"],
    }
    intent = {
        "sampling": "1",
        "pin": inspection["pin"],
        "run": binding["run"],
        "task": "turn",
        "generation": 1,
        "opportunity": "release",
        "opened_ns": ns(start + EARLY),
        "decide_by_ns": ns(now),
        "response_ns": ns(effect - now),
        "effect_by_ns": ns(effect),
        "ttl_ns": ns(11),
        "request": take,
        "reason": "low_score" if take else "local",
        "help": None,
        "estimate": {
            "quality": "unknown",
            "arrival": "unknown",
            "useful": "unknown",
            "risks": None,
        },
        **source,
    }
    uid = digest(canonical(intent))
    frame = None
    cols = ["extra_" + k for k in ("x", "y", "angle", "width")]
    if take:
        assert np.isfinite([float(row[k]) for k in cols]).all()
        evidence = {
            k: row[k] for k in ("seed", "sub", "stamp", "reply", "regrip", *cols)
        }
        evidence.update(
            calibration=source["calibration"], sampled_ns=ns(when), run=binding["run"]
        )
        frame = {
            "intent": uid,
            "id": "supplement",
            "sampled_ns": ns(when),
            "error_ns": "0",
            "arrived_ns": ns(now),
            "ready_ns": ns(now),
            "quality": "pass",
            "evidence": archive.put(canonical(evidence)),
            **source,
        }
    else:
        assert all(row[k] == "" for k in cols)
    return {
        "intent": intent,
        "current": uid,
        "frame": frame,
        "now_ns": ns(now if take else start + EARLY),
        "used": take,
    }


def controls(p):
    """Deliberately bad deliveries. Each modified intention also changes its ID."""

    def changed(**kw):
        i = p["intent"] | kw
        key = digest(canonical(i))
        return p | {"intent": i, "current": key, "frame": p["frame"] | {"intent": key}}

    now = int(p["now_ns"])
    yield "decision_late", p | {"now_ns": str(now + 1_000_000), "used": False}
    yield (
        "effect_late",
        changed(response_ns=str(int(p["intent"]["response_ns"]) + 1)) | {"used": False},
    )
    yield "stale", changed(ttl_ns=ns(10)) | {"used": False}
    yield "quality", p | {"frame": p["frame"] | {"quality": "fail"}, "used": False}
    yield "missing", p | {"frame": None, "used": False}
    yield "wrong_source", p | {"frame": p["frame"] | {"stream": "other"}}
    yield "obsolete_intent", p | {"current": None}
    yield "ineligible_use", p | {"now_ns": str(now + 1_000_000)}


def audit(folder, archive):
    # These are the files of the offline replay. They describe the evidence we
    # can recover from a CSV, not an installation manifest at the time of trial.
    config = contract()
    behavior = {
        "skill": (HERE / "thumb_relook_online.py").read_bytes(),
        "monitor": (HERE / "thumb_pause_online.py").read_bytes(),
        "verifier": (HERE / "thumb_pause_data.py").read_bytes(),
        "memory": (HERE.parent / "controls/thumb_relook_grasp.json").read_bytes(),
        "planner": (HERE / "thumb_relook_fit.py").read_bytes(),
        "model": (folder / "policy.json").read_bytes(),
        "arbiter": (HERE.parent / "deploy/thumb_gate/src/lib.rs").read_bytes(),
    }
    release = archive.publish(config, behavior)
    env = {
        "runtime": Path(__file__).read_bytes(),
        "adapter": (HERE / "thumb_relook_rust.py").read_bytes(),
        "transport": b"offline simulation, 10 ms image, 1 ms actuator",
        "plant": (HERE / "thumb_trials.py").read_bytes(),
        "calibration": (HERE / "thumb_once_camera.py").read_bytes()
        + (HERE / "thumb_once.py").read_bytes(),
    }
    packets = []
    results = []
    examples = {}
    counts = Counter()
    negatives = {}
    for split in ("test", "fine"):
        for r in rows(folder, split + "_rust.csv"):
            if r["policy"] != "full" or r["hold"] != "1":
                continue
            run = f"offline.{r['seed']}.{r['sub']}"
            env["scenario"] = canonical(
                {k: r[k] for k in ("seed", "sub", "noise", "group", "delay", "eta")}
            )
            pin = archive.prepare(release, config, env, world="simulation", run=run)
            inspection = archive.claim_simulation(pin, behavior | env)
            log = sampling.SamplingLog(inspection, task="turn", generation=1)
            p = record(r, inspection, archive)
            data = canonical(p)
            verdict = log.append(data)
            assert verdict["state"] == ("used" if p["used"] else "skipped")
            packets.append(data)
            results.append(verdict)
            counts.update(log.counts())
            examples.setdefault(r["stamp"], p)
            if not negatives and p["used"]:
                try:
                    log.append(data)
                except Refusal as e:
                    assert str(e) == "closed_opportunity"
                    negatives["duplicate_log"] = str(e)
                else:
                    raise AssertionError("double use")
                for label, bad in controls(p):
                    buf = canonical(bad)
                    result = sampling.check(buf)
                    assert label == (result["error"] or result["reason"])
                    packets.append(buf)
                    results.append(result)
                    negatives[label] = result
    binary = FRAMEWORK / "target/release/weftlark-sampling"
    raw = subprocess.run(
        [binary],
        input=b"\n".join(packets) + b"\n",
        capture_output=True,
        check=True,
        timeout=30,
    )
    assert results == [parse(s) for s in raw.stdout.splitlines()]
    assert len(negatives) == 9 and set(examples) == {"0", "40", "100"}
    return {
        "use": "offline audit only",
        "release": release,
        "counts": dict(counts),
        "python_rust_rows": len(results),
        "examples": examples,
        "controls": negatives,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path, nargs="?", default=REPORT)
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        out = audit(args.folder, Archive(directory))
    (args.folder / "sampling.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out["counts"])
