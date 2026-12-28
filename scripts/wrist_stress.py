"""Check wrist-only estimates, short visual dropouts and withheld actions.

Images from this script are independent of those used by the controller.
Each optical variant sees the same motion. Ground truth is used only after
each pose estimate for scoring. Synthetic disturbances are reproducible.
"""

import argparse
import json

import numpy as np
from magic_coin import model
from magic_model import OUT
from magic_vision import palm_pose
from wrist_coin import brass, locate, phase
from wrist_drop import perform
from wrist_preflight import OPTICS, set_optics
from wrist_sensor import Reader

SAMPLES = (
    200,
    1020,
    1160,
    1320,
    1360,
    1380,
    1400,
    1420,
    1430,
    1480,
    1550,
    1800,
    2200,
    3120,
    4370,
)
VARIANTS = ("nominal", "shift", "tilt", "focal", "combined", "large", "dark", "noise")
DELAY_TRIAL = (1320, 1330, 1340, 1350, 1360, 1370)
LOST = (1380, 1390, 1400, 1410)
NAME = "wrist_stress"


def images(q):
    # Vary the real camera, leaving the calibration in the estimator
    # untouched. All shifts are in the hand frame, in mm.
    m = model(True, wrist=True)
    sensor = Reader(m)
    try:
        for key, dp, yaw, focal in OPTICS:
            set_optics(m, dp, yaw, focal)
            for t in SAMPLES:
                yield f"{key}_{t}", sensor.read(q[t * 8])
        # Approximate finite exposure by uniformly sampling a short interval.
        set_optics(m, *OPTICS[0][1:])
        for t in range(1330, 1460, 10):
            for delta in (-16, -8, -4, -2, 0, 2, 4, 8, 16):
                yield f"ex_{t}_{delta}", sensor.read(q[t * 8 + delta])
    finally:
        sensor.close()


def score(rows):
    accepted = [err for err, _ in rows if err is not None]
    return {
        "frames": len(rows),
        "accepted": len(accepted),
        "phase_errors": sum(int(b) for _, b in rows),
        "median_mm": float(np.median(accepted)) if accepted else None,
        "max_mm": max(accepted) if accepted else None,
    }


def compare(rgb, truth):
    result = locate(rgb)
    if not result["accepted"]:
        return None, False
    error = float(np.linalg.norm(result["center_mm"] - truth))
    # Reject declaring a support when the center is outside its envelope.
    state = phase(result)
    false = (
        state == "palm"
        and (
            not 17.0 < truth[0] < 25.0
            or abs(truth[1]) > 20.0
            or not 46.0 < truth[2] < 90.0
        )
    ) or (
        state == "pinch" and np.linalg.norm(truth - np.r_[81.79, 32.80, 115.14]) > 4.0
    )
    return error, bool(false)


def disturbances(data, y):
    random = np.random.default_rng(126)
    reports = {}
    for variant in VARIANTS:
        rows = []
        for t in SAMPLES:
            if variant in ("dark", "noise"):
                image = data[f"nominal_{t}"].astype(float)
                if variant == "dark":
                    image *= 0.5
                else:
                    image += random.normal(0.0, 9.0, image.shape)
                rgb = np.rint(image.clip(0, 255)).astype(np.uint8)
            else:
                rgb = data[f"{variant}_{t}"]
            rows.append(compare(rgb, y[t * 8]))
        reports[variant] = score(rows)
    for span in (4, 8, 16):
        rows = []
        for t in range(1330, 1460, 10):
            pixels = [
                data[f"ex_{t}_{s}"] for s in (-span, -span // 2, 0, span // 2, span)
            ]
            rgb = np.rint(np.mean(pixels, axis=0)).astype(np.uint8)
            rows.append(compare(rgb, y[t * 8]))
        reports["exposure_" + str(span // 4) + "ms"] = score(rows)
    for frac in (0.1, 0.25, 0.5, 1.0):
        rows = []
        for t in SAMPLES:
            rgb = data["nominal_" + str(t)]
            v, u = np.nonzero(brass(rgb))
            for x in (u, v):
                for sign in (-1, 1):
                    im = rgb.copy()
                    threshold = np.min(x * sign) + np.ptp(x) * frac
                    hide = x * sign <= threshold
                    im[v[hide], u[hide]] = 0
                    rows.append(compare(im, y[t * 8]))
        reports["occlude_" + str(round(frac * 100))] = score(rows)
    return reports


def bridge(history, missing_ms):
    """Known gravity, unknown launch state, short and *uncertified* prediction.

    Camera estimates are transformed into the world using palm encoders.
    Propagation permits no action and stops before inferred palm impact.
    """
    end = history[-1][0]
    ts = (np.array([t for t, _ in history]) - end) * 0.001
    X = np.c_[np.ones(len(ts)), ts]
    positions = np.stack([p for _, p in history])
    pred = {"last": positions[-1]}
    if not (0 < missing_ms - end <= 40 and len(history) >= 4):
        return {}
    horizon = (missing_ms - end) * 0.001
    for mode, g in (("uniform", 0.0), ("gravity", -9810.0)):
        a = np.r_[0.0, 0.0, g]
        obs = positions - 0.5 * np.outer(ts * ts, a)
        p, v = np.linalg.lstsq(X, obs, rcond=None)[0]
        if mode == "gravity" and (
            np.max(np.linalg.norm(X @ np.stack([p, v]) - obs, axis=1)) > 1.8
            or v[2] > -180.0
            or v[2] < -1300.0
        ):
            return {}
        pred[mode] = p + v * horizon + 0.5 * horizon * horizon * a
    return pred


def predict(src, q):
    m = model(wrist=True)
    history = []
    for t in DELAY_TRIAL:
        rgb = src["wrist_" + str(t)]
        estimate = locate(rgb)
        pos, B = palm_pose(m, q[t * 8, :58])
        history.append((t, pos * 1000.0 + B @ estimate["center_mm"]))
    report = []
    for t in LOST:
        output = bridge(history, t)
        if not output:
            raise ValueError("Rejected flight phase")
        # The controller never receives these reference positions.
        truth = q[8 * t, 58:61] * 1000.0
        report.append(
            {
                "gap_ms": t - history[-1][0],
                **{
                    k + "_mm": float(np.linalg.norm(v - truth))
                    for k, v in output.items()
                },
            }
        )
    assert not bridge(history, 1420)
    return report


def record(check=False, saved=False):
    output = OUT / (NAME + ".json")
    path = OUT / (NAME + ".npz")
    with np.load(OUT / "wristdrop.npz") as src:
        q, y = src["qpos"], src["local_mm"]
        if not (saved or check):
            np.savez_compressed(path, **dict(images(q)))
        with np.load(path) as f:
            for t in SAMPLES:
                if "wrist_" + str(t) in src:
                    np.testing.assert_array_equal(f[f"nominal_{t}"], src[f"wrist_{t}"])
            quality = disturbances(f, y)
        report = {"tests": quality, "prediction": predict(src, q)}
        # All readings after 3.06 s are withheld. This trial must not
        # authorize the final motion even if the physics remains stable.
        r, info, _ = perform(saved=src, blind_until=4500)
        assert not info["passed"] and info["decisions"]["open_ms"] is None
        assert info["final_support_fraction"] > 0.99
        np.testing.assert_array_equal(q[: 3420 * 8 + 1], r["qpos"][: 3420 * 8 + 1])
        report["permanent_loss"] = {
            "decision": info["decisions"],
            "contact_fraction": info["final_support_fraction"],
            "final_center_palm_mm": info["final_center_palm_mm"],
            "withheld": True,
        }
    assert quality["nominal"]["accepted"] == len(SAMPLES)
    assert quality["occlude_100"]["accepted"] == 0
    assert report["prediction"][-1]["gravity_mm"] < 1.5
    content = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if check:
        assert output.read_text() == content
    else:
        output.write_text(content)
    print(content, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--saved", action="store_true")
    record(**vars(parser.parse_args()))
