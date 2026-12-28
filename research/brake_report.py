"""Extract, replay and audit the same brake windows with and without the simulator's speed channel."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deploy/hand_edge"))
from encoder_brake import AngleBrake, guarded
from pass_policy import END, Retention

SOURCES = {"sweep/sensor": 10, "response/relieve": 10, "relief/relieve": 4}
# The remaining archived first pairs include planned repetitions. "stop" means
# the visual AND retention condition, even when the planner ignored that vote.
OTHERS = {
    "corner_spin/base": 2,
    "corner_spin/guard": 2,
    "desk": 18,
    "forget": 8,
    "grips/nominal": 4,
    "grips/random": 4,
    "probe/default": 6,
    "probe/fused": 6,
    "pulse": 8,
    "relief/adaptive": 4,
    "response/adaptive": 10,
    "response/calibrate": 10,
    "response/lead": 10,
    "slow": 8,
    "stop": 8,
    "sweep/planned": 10,
}
WIDTHS = (2, 5, 11, 21)
DEST = ROOT / "reports/timing/brake"


def file_hash(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def control(measured, prior, width):
    """Use only the sensor stream. No event log or reference velocity argument."""
    trial = AngleBrake(width)
    velocities = []
    for i, (pos, command) in enumerate(zip(measured, prior, strict=True)):
        value = trial.observe(i, command, pos)
        if value is not None:
            velocities.append(value)
    return trial.report(), np.stack(velocities[-40:])


def reference(angles, requests, speed):
    test = Retention()
    for parts in zip(requests[-40:], angles[-40:], speed, strict=True):
        test.observe(*parts)
    return test.report()


def extract(base, destination, sources, targeted=None):
    """Rebuild measured and reference arrays separately using the original immutable episode IDs."""
    destination.mkdir(parents=True, exist_ok=True)
    summaries, records, angles, requests, velocities = [], [], [], [], []
    for name, n in sources.items():
        folder = base / name
        results = folder / "results.jsonl"
        selected = [
            a
            for a in map(json.loads, results.read_text().splitlines())
            if targeted is not None or a["case"]["pair"] == 0
        ]
        assert len(selected) == n and len({a["id"] for a in selected}) == n
        scenarios = {
            (v["case"]["group"], v["case"]["pair"], v["case"]["sign"]) for v in selected
        }
        assert len(scenarios) == n and all(
            (g, p, -s) in scenarios for g, p, s in scenarios
        )
        if targeted is not None:
            expected = {x["id"]: x["case"] for x in targeted[name]["plans"]}
            assert expected == {r["id"]: r["case"] for r in selected}
        for row in sorted(selected, key=lambda r: r["id"]):
            case = row["case"]
            assert not row["binary"]
            src = folder / f"{case['group']}_{case['pair']}_{case['sign']:+d}.npz"
            with np.load(src, allow_pickle=False) as raw:
                q, v, u = (raw[k] for k in ("encoders", "v", "demand"))
            assert q.shape == u.shape == (len(v), 73)
            metadata = {
                "source": name,
                "episode": row["id"],
                "group": case["group"],
                "sign": case["sign"],
            }
            attempts = 0
            for i, event in enumerate(row["events"]):
                if event["state"] != "spin":
                    continue
                attempts += 1
                end = event["t"] + event["probe_ms"] + END
                side = event["side"]
                # An empty hand may physically retreat before the next event
                # "recover" is emitted. Its brake still ends at the scheduled time.
                after = row["events"][i + 1]
                retreat = after["state"] == "recover" and not event["retained"]
                assert (
                    (after["t"] == end or (retreat and after["t"] > end))
                    and side in (0, 1)
                    and end <= len(q)
                )
                # t800_dual.RH and LH, using the hand that received this pen.
                j = (49, 20)[side]
                measured = q[end - 60 : end, j : j + 22].copy()
                prior = u[end - 61 : end - 1, j : j + 22].copy()
                # The simulator stores velocity AFTER the step, hence -1.
                speed = v[end - 41 : end - 1, j : j + 22].copy()
                check = reference(measured, prior, speed)
                # Demand is recorded before actuator limits. Check that the aggregate
                # observed load really reproduces the post-limit firmware readback.
                for key in ("brake_speed", "brake_load_mrad", "retained"):
                    np.testing.assert_allclose(
                        check[key], event[key], rtol=0, atol=1e-12
                    )
                angles.append(measured)
                requests.append(prior)
                velocities.append(speed)
                records.append(
                    {
                        **metadata,
                        "number": attempts,
                        "end_ms": end,
                        "side": side,
                        "visual": event["forecast"]["approved"],
                        **(
                            {"t": event["t"], "probe_ms": event["probe_ms"]}
                            if targeted is not None
                            else {}
                        ),
                        **check,
                    }
                )
            summaries.append(
                {
                    **metadata,
                    "spins": attempts,
                    "filename": src.name,
                    "source_sha256": file_hash(src),
                }
            )
    np.savez_compressed(destination / "samples.npz", angles=angles, previous=requests)
    np.savez_compressed(destination / "reference.npz", speeds=velocities)
    record = {
        "episodes": summaries,
        "windows": records,
        "samples": file_hash(destination / "samples.npz"),
        "reference": file_hash(destination / "reference.npz"),
    }
    (destination / "manifest.json").write_text(
        json.dumps(record, allow_nan=False, sort_keys=True, indent=2) + "\n"
    )


def decide(item, permissions):
    keep = bool(permissions["retained"])
    return "stop" if keep and item["visual"] else "hold" if keep else "not_retained"


def verify(destination, sources):
    manifest = json.loads((destination / "manifest.json").read_text())
    for k in ("samples", "reference"):
        assert file_hash(destination / (k + ".npz")) == manifest[k]
    with np.load(destination / "samples.npz", allow_pickle=False) as z:
        assert set(z.files) == {"angles", "previous"}
        q, u = z["angles"], z["previous"]
    with np.load(destination / "reference.npz", allow_pickle=False) as z:
        assert z.files == ["speeds"]
        v = z["speeds"]
    scenes = manifest["episodes"]
    ids = {(s["source"], s["episode"]): s for s in scenes}
    assert len(ids) == len(scenes) == sum(sources.values())
    assert all(sum(s["source"] == k for s in scenes) == n for k, n in sources.items())
    windows = manifest["windows"]
    assert len(windows) == sum(s["spins"] for s in scenes)
    assert q.shape == u.shape == (len(windows), 60, 22) and v.shape == (
        len(windows),
        40,
        22,
    )
    assert all(np.isfinite(x).all() for x in (q, u, v))
    first = set()
    rows = []
    indices = []
    for i, w in enumerate(windows):
        ident = (w["source"], w["episode"])
        indices.append((*ident, w["number"]))
        assert ids[ident]["group"] == w["group"] and ids[ident]["sign"] == w["sign"]
        orig = reference(q[i], u[i], v[i])
        for k in orig:
            np.testing.assert_allclose(orig[k], w[k], rtol=0, atol=1e-12)
        for width in WIDTHS:
            test, vel = control(q[i], u[i], width)
            assert orig["brake_load_mrad"] == test["brake_load_mrad"]
            delta = vel[:, 13:] - v[i, :, 13:]
            a, b = decide(w, orig), decide(w, test)
            key = (*ident, width)
            rows.append(
                {
                    **{
                        k: w[k]
                        for k in (
                            "source",
                            "episode",
                            "group",
                            "sign",
                            "number",
                            "side",
                            "end_ms",
                            "visual",
                        )
                    },
                    "width": width,
                    "guard": guarded(test) if width == 11 else "",
                    "actual_rad_s": orig["brake_speed"],
                    "estimated_rad_s": test["brake_speed"],
                    "abs_error_rad_s": abs(test["brake_speed"] - orig["brake_speed"]),
                    "rms_rad_s": float(np.sqrt(np.mean(delta**2))),
                    "speed_gate_diff": (test["brake_speed"] < 0.28)
                    != (orig["brake_speed"] < 0.28),
                    "ref_retained": orig["retained"],
                    "est_retained": test["retained"],
                    "reference": a,
                    "estimate": b,
                    "first_change": key not in first and a != b,
                    "same_prefix": key not in first,
                }
            )
            if a != b:
                first.add(key)
    assert indices == [
        (s["source"], s["episode"], j + 1) for s in scenes for j in range(s["spins"])
    ]
    print(
        len(scenes),
        "retained archives,",
        sum(not s["spins"] for s in scenes),
        "without turns,",
        len(windows),
        "windows",
    )
    return rows


def verify_audit(destination):
    manifest = json.loads((destination / "manifest.json").read_text())
    audit = json.loads((destination / "audit.json").read_text())
    assert audit["gravity"] == [0.0, 0.0, -9.81] and audit["timestep"] == 0.0005
    assert audit["total_ms"] == sum(row["duration_ms"] for row in audit["cases"])
    required = {"q", "v", "depth", "force", "tau", "support", "hits"}
    for x, y in zip(manifest["episodes"], audit["cases"], strict=True):
        assert (
            x["source"],
            x["episode"],
            x["filename"],
            x["source_sha256"],
            x["spins"],
        ) == (y["study"], y["id"], y["archive"], y["sha256"], y["turns_scored"])
        err = y["max_error"]
        assert required <= err.keys() <= required | {"fixture"}
        assert all(0 <= v <= 1e-9 for v in err.values())
    print(
        "Motor replay matched",
        len(audit["cases"]),
        "episodes,",
        audit["total_ms"],
        "ms",
    )


def prior_match(destination, targeted, write):
    verify_audit(destination)
    manifest = json.loads((destination / "manifest.json").read_text())
    entries = manifest["windows"]
    rows = []
    old_keys = ("t", "side", "probe_ms", "brake_speed", "brake_load_mrad", "retained")
    for name, study in targeted.items():
        assert len(study["veto"]) * 2 == len(study["plans"])
        for capture in study["plans"]:
            i = capture["id"]
            new = [
                {k: r[k] for k in old_keys}
                for r in entries
                if r["source"] == name and r["episode"] == i
            ]
            old = capture["old"]
            veto = any(u["brake_speed"] >= 0.28 for u in old)
            assert veto == (i in study["veto"])
            assert any(
                episode["source"] == name and episode["episode"] == i
                for episode in manifest["episodes"]
            )
            rows.append(
                {
                    "source": name,
                    "episode": i,
                    "old_speed_veto": veto,
                    "new_speed_veto": any(u["brake_speed"] >= 0.28 for u in new),
                    "identical_brakes": old == new,
                    "old_attempts": len(old),
                    "new_attempts": len(new),
                }
            )
    print("Speed vetoes, repeated from table")
    for veto in (False, True):
        chosen = [v for v in rows if v["old_speed_veto"] == veto]
        print(
            veto,
            len(chosen),
            "same",
            sum(v["identical_brakes"] for v in chosen),
            "speed veto",
            sum(v["new_speed_veto"] for v in chosen),
        )
    table(destination / "replication.csv", rows, write)


def table(csv_file, rows, write):
    if write:
        with csv_file.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    else:
        with csv_file.open() as f:
            for saved, actual in zip(csv.DictReader(f), rows, strict=True):
                assert saved.keys() == actual.keys()
                for key, x in actual.items():
                    if isinstance(x, float):
                        assert np.isclose(x, float(saved[key]), rtol=1e-10, atol=1e-10)
                    else:
                        assert str(x) == saved[key]


def report(rows, destination, write):
    table(destination / "decisions.csv", rows, write)
    decision = [r for r in rows if r["width"] == 11]
    for verdict in ("keep", "uncertain", "reject"):
        chosen = [v for v in decision if v["guard"] == verdict]
        print(
            verdict,
            len(chosen),
            "orig retained",
            sum(v["ref_retained"] for v in chosen),
            "orig speed veto",
            sum(v["actual_rad_s"] >= 0.28 for v in chosen),
        )
    for width in WIDTHS:
        batch = [r for r in rows if r["width"] == width]
        print(
            width,
            "samples. abs err p50 p95 max",
            np.round(
                np.percentile([v["abs_error_rad_s"] for v in batch], [50, 95, 100]), 5
            ),
            "speed verdicts changed",
            sum(v["speed_gate_diff"] for v in batch),
            "gained/removed retention",
            sum(v["est_retained"] and not v["ref_retained"] for v in batch),
            sum(v["ref_retained"] and not v["est_retained"] for v in batch),
            "stop verdict changes",
            sum((v["reference"] == "stop") != (v["estimate"] == "stop") for v in batch),
            "episodes changed",
            sum(v["first_change"] for v in batch),
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions to recompute the audit")
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument(
        "--extract",
        type=Path,
        help="Directory containing full v5 motor and sensor archives",
    )
    args.add_argument("--dir", type=Path, default=DEST)
    args.add_argument("--write", action="store_true")
    subset = args.add_mutually_exclusive_group()
    subset.add_argument(
        "--stress",
        action="store_true",
        help="Speed vetoes and opposing internal weights",
    )
    subset.add_argument(
        "--others", action="store_true", help="Replay the other archived first pairs"
    )
    opts = args.parse_args()
    sources = OTHERS if opts.others else SOURCES
    if opts.others:
        opts.dir = opts.dir / "others"
    targeted = None
    if opts.stress:
        targeted = json.loads((opts.dir / "stress.json").read_text())
        sources = {name: len(v["plans"]) for name, v in targeted.items()}
        opts.dir = opts.dir / "stress"
    if opts.extract:
        if not opts.write:
            args.error("Re-extraction requires --write")
        extract(opts.extract, opts.dir, sources, targeted)
        if targeted is not None:
            (opts.dir / "audit.json").write_bytes(
                (opts.extract / "audit.json").read_bytes()
            )
    if targeted is not None:
        prior_match(opts.dir, targeted, opts.write)
    report(verify(opts.dir, sources), opts.dir, opts.write)
    assert {"torch", "mujoco", "scipy"}.isdisjoint(sys.modules)
