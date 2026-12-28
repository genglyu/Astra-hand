"""Replay the fast final acceleration check on archived signals, plus a sensor-only probe."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from brake_report import (
    DEST,
    OTHERS,
    SOURCES,
    control,
    extract,
    file_hash,
    reference,
    table,
    verify,
)
from encoder_brake import AngleBrake, guarded, terminal_guard

FRESH = {"hold/independent/" + mode: 24 for mode in ("ontime", "late", "hold")}
CASES_HASH = "3a398a232565f45d56e95a827199068013b5f3db519d744f2b26380f8644d49b"
SEED = 6281493
SAMPLES = 512


def fresh(base, dest):
    source = base / "hold/independent/cases.json"
    assert file_hash(source) == CASES_HASH
    cases = json.loads(source.read_text())
    assert len(cases) == 24
    selected = {}
    for name in FRESH:
        params = json.loads((base / name / "protocol.json").read_text())
        assert params["cases"] == cases and params["seed"] == 39104041
        assert name.endswith("/" + params["timing"])
        selected[name] = {"plans": [{"id": i, "case": c} for i, c in enumerate(cases)]}
    extract(base, dest, FRESH, selected)


def study(path, sources, write, new=False):
    if new:
        # Preserve all four differentiation widths for the independent cohort.
        table(path / "decisions.csv", verify(path, sources), write)
    info = json.loads((path / "manifest.json").read_text())
    assert info["samples"] == file_hash(path / "samples.npz")
    assert info["reference"] == file_hash(path / "reference.npz")
    with np.load(path / "samples.npz", allow_pickle=False) as data:
        q, u = data["angles"], data["previous"]
    # Finish both angle-only decisions before opening the scoring channel.
    estimates = []
    for readings, requests in zip(q, u, strict=True):
        fit, v = control(readings, requests, 11)
        latest = v[-1]
        estimates.append((fit, latest, guarded(fit), terminal_guard(fit, latest)))
    with np.load(path / "reference.npz", allow_pickle=False) as data:
        speed = data["speeds"]
    rows = []
    for i, (w, (fit, end, before, after)) in enumerate(
        zip(info["windows"], estimates, strict=True)
    ):
        observed = reference(q[i], u[i], speed[i])
        for key in observed:
            np.testing.assert_allclose(observed[key], w[key], atol=1e-12, rtol=0.0)
        assert after == before or (before, after) == ("keep", "uncertain")
        rows.append(
            {
                **{
                    k: w[k]
                    for k in (
                        "source",
                        "episode",
                        "number",
                        "sign",
                        "visual",
                        "retained",
                        "brake_speed",
                    )
                },
                "estimated": fit["brake_speed"],
                "last_estimate": float(np.max(abs(end[13:]))),
                "last_axis": int(np.argmax(abs(end[13:])) + 13),
                "last_actual": float(np.max(abs(speed[i, -1, 13:]))),
                "before": before,
                "after": after,
                "extra_abstention": after != before,
                "erroneous_keep": after == "keep" and not w["retained"],
                "erroneous_reject": after == "reject" and w["retained"],
            }
        )
    table(path / "terminal.csv", rows, write)
    for name in FRESH if new else (path.name,):
        a = [v for v in rows if not new or v["source"] == name]
        print(name, len(a), "vetoes", sum(v["brake_speed"] >= 0.28 for v in a))
        for method in ("before", "after"):
            print(
                method,
                *(
                    sum(v[method] == k for v in a)
                    for k in ("keep", "uncertain", "reject")
                ),
                "erroneous keep/reject",
                sum(v[method] == "keep" and not v["retained"] for v in a),
                sum(v[method] == "reject" and v["retained"] for v in a),
                "withheld ordinary vote",
                sum(v[method] != "keep" and v["retained"] and v["visual"] for v in a),
            )


def check_one(q, p90, last, before, after):
    angles = np.zeros((len(q), 22))
    angles[:, 13:] = q
    requests = angles.copy()
    requests[:, [14, 19]] += np.array([0.04, -0.045])
    fit, v = control(angles, requests, 11)
    np.testing.assert_allclose(
        [fit["brake_speed"], abs(v[-1, 13:]).max()], [p90, last], rtol=1e-12, atol=1e-12
    )
    assert guarded(fit) == before and terminal_guard(fit, v[-1]) == after


def probes(path, write):
    rng = np.random.default_rng(SEED)
    guard = 3.0 * 0.36 / np.sqrt(110)
    weights = AngleBrake(11).weights
    rows = []
    for peak in (0.0, 0.18, 0.28, 0.32, 0.50):
        for dt in (3, 5, 7, 9, 12, 20, 40) if peak else (0,):
            t = np.maximum(0.0, np.arange(-49, 1) + dt)
            rate = peak * np.minimum(1.0, t / 3)
            # The angular displacement is continuous at the end of the ramp.
            angle = peak * 0.001 * np.where(t >= 3.0, t - 1.5, t**2 / 6)
            measured = rng.normal(0.0, 0.00036, (SAMPLES, 50, 9))
            measured[:, :, 4] += angle
            values = (
                np.lib.stride_tricks.sliding_window_view(measured, 11, axis=1) @ weights
            )
            peaks = abs(values).max(axis=2)
            p90 = np.quantile(peaks, 0.9, axis=1)
            latest = peaks[:, -1]
            before = np.where(
                p90 + guard < 0.28,
                "keep",
                np.where(p90 - guard >= 0.28, "reject", "uncertain"),
            )
            after = np.where(
                (before == "keep") & (latest + guard >= 0.28), "uncertain", before
            )
            for i in (0, 257, 511):
                check_one(measured[i], p90[i], latest[i], before[i], after[i])
            true = float(np.quantile(rate[-40:], 0.9))
            rows.append(
                {
                    "peak_rad_s": peak,
                    "ms": dt,
                    "true_p90_rad_s": true,
                    "veto": true >= 0.28,
                    "n": SAMPLES,
                    "median_estimated_p90": float(np.median(p90)),
                    "median_latest": float(np.median(latest)),
                    **{
                        method + "_" + k: int((condition == k).sum())
                        for method, condition in (("before", before), ("after", after))
                        for k in ("keep", "uncertain", "reject")
                    },
                }
            )
    table(path / "acceleration.csv", rows, write)
    for method in ("before", "after"):
        print(
            "Probe",
            method,
            "kept on speed veto",
            sum(v[method + "_keep"] for v in rows if v["veto"]),
            "/",
            sum(v["n"] for v in rows if v["veto"]),
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract-fresh", type=Path)
    parser.add_argument("--write", action="store_true")
    parser.add_argument(
        "--initial",
        action="store_true",
        help="Exclude later independent images and encoder data",
    )
    parser.add_argument("--dir", type=Path, default=DEST)
    o = parser.parse_args()
    if o.extract_fresh:
        if not o.write or o.initial:
            parser.error("Fresh extraction needs --write and the independent group")
        fresh(o.extract_fresh, o.dir / "fresh")
    probes(o.dir, o.write)
    stress = {
        n: len(s["plans"])
        for n, s in json.loads((o.dir / "stress.json").read_text()).items()
    }
    for study_path, counts in (
        (o.dir, SOURCES),
        (o.dir / "others", OTHERS),
        (o.dir / "stress", stress),
    ):
        study(study_path, counts, o.write)
    if not o.initial:
        study(o.dir / "fresh", FRESH, o.write, new=True)
    assert {"torch", "mujoco", "scipy"}.isdisjoint(sys.modules)
