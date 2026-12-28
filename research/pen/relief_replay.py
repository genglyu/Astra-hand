"""Check first-turn grip relief using the published NumPy runtime and RGB.

The inference function only sees the local motor request for the opening,
the corresponding encoder history, a planner direction, and time-stamped
close-camera frames plus joint angles during the turn. No velocity is used:
this checks commands and the visual forecast, not the separate brake veto.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EDGE = ROOT / "deploy/hand_edge"
EXTRA = ROOT / "scripts/pass_delay.py"
sys.path[:0] = [str(EDGE), str(EXTRA.parent)]

import hand_runtime as runtime
import pass_delay as correction
from pass_policy import END, FRAME, LAG, PROBE

INPUTS = {
    "direction",
    "opening_request",
    "opening_angles",
    "exposure_ms",
    "near_rgb",
    "angles",
}
FILES = ("actor.npz", "observer.npz", "cal.npz", "hand_runtime.py", "pass_policy.py")
WINDOW = PROBE + END


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_inputs(samples):
    if set(samples) != INPUTS:
        raise ValueError("Unexpected or missing input channel")
    if samples["direction"].shape or samples["direction"].item() not in (-1, 1):
        raise ValueError("Invalid axial direction")
    times = np.arange(0, WINDOW, FRAME) - LAG
    if not np.array_equal(samples["exposure_ms"], times):
        raise ValueError("Missing or shifted close-camera exposure")
    rgb = samples["near_rgb"]
    if rgb.shape != (len(times), 360, 480, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected near RGB camera frames")
    for name in ("opening_request", "opening_angles", "angles"):
        shape = (WINDOW if name == "angles" else 360, 22)
        if (
            samples[name].shape != shape
            or samples[name].dtype != np.float64
            or not np.isfinite(samples[name]).all()
        ):
            raise ValueError(f"Invalid {name}")


def infer(samples, weights, timer):
    check_inputs(samples)
    delay, excess = timer.call(
        "opening",
        correction.opening_delay,
        samples["opening_request"],
        samples["opening_angles"],
    )
    ctrl = correction.CalibratedStream(
        weights["actor"], None, weights["observer"], "relieve", excess
    )
    direction = int(samples["direction"])
    commands = np.empty_like(samples["angles"])
    for t, q in enumerate(samples["angles"]):
        tick = perf_counter_ns()
        if t % FRAME == 0:
            i = t // FRAME
            _, ends = timer.call(
                "near_rgb", runtime.frame, samples["near_rgb"][i], direction
            )
            ctrl.image(int(samples["exposure_ms"][i]), t, ends)
        action = timer.call("turn_update", ctrl.update, t, q)
        commands[t] = weights["cal"]["probe"] if action is None else action
        elapsed = (perf_counter_ns() - tick) * 1e-3
        timer.t["packet"].append(elapsed)
        if t % FRAME == 0:
            timer.t["packet_with_rgb"].append(elapsed)
    forecast = timer.call("forecast", ctrl.horizon.report)
    info = ctrl.info()
    return {
        "response": [delay, excess],
        "commands": commands,
        "state": [ctrl.start, ctrl.estimate],
        "calibration": [info[k] for k in ("advance_ms", "relief_mrad", "relief_ms")],
        "forecast": [forecast[k] for k in (*runtime.FORECAST, "approved")],
    }


def verify(folder):
    if (
        Path(runtime.__file__).resolve().parent != EDGE
        or Path(correction.__file__).resolve() != EXTRA
    ):
        raise RuntimeError("Unexpected deployed code path")
    manifest = json.loads((folder / "manifest.json").read_text())
    weights = {k: runtime.load(EDGE, k + ".npz") for k in ("actor", "observer", "cal")}
    timer = runtime.Timing()
    rows = []
    for i, item in enumerate(manifest["archives"]):
        if item["status"] == "no_spin":
            rows.append({"id": item["id"], "status": item["status"]})
            continue
        name = f"sensors_{i}.npz"
        assert digest(folder / name) == item["sensors_sha256"]
        predicted = infer(runtime.load(folder, name), weights, timer)
        # Expected records remain unopened until after all commands and
        # forecasts for this run have been produced.
        name = f"expected_{i}.npz"
        assert digest(folder / name) == item["expected_sha256"]
        expected = runtime.load(folder, name)
        assert predicted.keys() == expected.keys()
        errors = {}
        for key, value in predicted.items():
            diff = np.abs(expected[key] - value)
            np.testing.assert_allclose(expected[key], value, rtol=0, atol=1e-10)
            errors[key] = float(diff.max())
        rows.append(
            {
                "id": item["id"],
                "status": item["status"],
                "opening_ms": item["opening_ms"],
                "spin_ms": item["spin_ms"],
                "response_ms": predicted["response"][0],
                "relief_ms": predicted["calibration"][2],
                "max_abs": errors,
            }
        )
    if set(sys.modules).intersection(("mujoco", "torch", "scipy")):
        raise RuntimeError("Unexpected simulation or training imports")
    n = sum(row["status"] == "first_spin" for row in rows)
    report = {
        "batch": manifest["batch"],
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "manifest_sha256": digest(folder / "manifest.json"),
        "audit_sha256": manifest["audit_sha256"],
        "protocol_sha256": manifest["protocol_sha256"],
        "deployed_sha256": {name: digest(EDGE / name) for name in FILES},
        "pass_delay_sha256": digest(EXTRA),
        "channels": sorted(INPUTS),
        "eligible_archives": len(rows),
        "first_spins": n,
        "commands_22d": n * WINDOW,
        "close_frames": n * (WINDOW // FRAME),
        "maximum_absolute_error": max(
            (max(row["max_abs"].values()) for row in rows if "max_abs" in row),
            default=None,
        ),
        "timing": timer.report(),
        "rows": rows,
    }
    (folder / "receipt.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k
                in (
                    "batch",
                    "eligible_archives",
                    "first_spins",
                    "commands_22d",
                    "close_frames",
                    "maximum_absolute_error",
                    "timing",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Replay verification must be enabled")
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    verify(parser.parse_args().folder)
