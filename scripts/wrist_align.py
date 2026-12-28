"""Offline optical alignment from two empty-hand poses and a held-out pose.

Only the hand and its measured encoder angles provide correspondences. No
target coordinates, depth, contact mask, or test coin enters calibration.
All experiments use simulated RGB. No robot connection.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from magic_model import OUT, compile_xml
from magic_vision import palm_pose
from nail_coin_model import GRIP, O, model
from nail_scan import RAISE
from nail_vision import LOOK, intrinsics, sweep
from nails import attach as mount
from scipy.ndimage import distance_transform_edt, gaussian_filter, median_filter
from scipy.spatial.transform import Rotation
from t800_model import assemble
from t800_trial import HAND
from wrist_contour import compare, distance
from wrist_preflight import load
from wrist_sensor import CAM, SIZE, Reader, attach

NAME = "wrist_align"
# Millimetres in the palm frame, degrees of rotation in optical coordinates,
# and percentage change to the common focal length of the two pixel axes.
DELTA = np.r_[0.58, 0.58, 1.0, 0.44, 0.44, 0.74, 1.0]
UNITS = ["mm", "mm", "mm", "deg", "deg", "deg", "percent"]


def change_camera(m, offset):
    """Shift the optical assembly within the bracket, keeping physical shells."""
    i = m.camera(CAM).id
    center, ray, f = intrinsics(offset)
    m.cam_pos[i] = center * 0.001
    m.cam_quat[i] = Rotation.from_matrix(ray @ np.diag([1.0, -1.0, -1.0])).as_quat(
        scalar_first=True
    )
    m.cam_fovy[i] = np.degrees(2.0 * np.arctan(SIZE[1] * 0.5 / f))


def capture(reader, poses, offset):
    change_camera(reader.m, offset)
    return np.stack([reader.read(q) for q in poses])


def field(images):
    """A signed pixel distance, positive inside the hand in a dark booth."""
    out = []
    for im in images:
        if im.dtype != np.uint8 or im.shape != (SIZE[1], SIZE[0], 3):
            raise ValueError("Invalid RGB frame")
        mask = median_filter(im.min(axis=2), 3) > 32
        if not 0.15 < mask.mean() < 0.95:
            raise ValueError("Missing empty-hand silhouette")
        out.append(
            gaussian_filter(
                distance_transform_edt(mask) - distance_transform_edt(~mask), 1.0
            )
        )
    return np.stack(out)


def booth():
    root = attach(assemble("empty", True, dual=False))
    mount(root)
    return compile_xml(root)


def poses():
    with np.load(OUT / "nail_preflight.npz") as source:
        calibration = source["poses_rad"]
    third = calibration[0].copy()
    third[HAND] = GRIP
    return np.vstack([calibration, third])


class ContourFit:
    def __init__(self, reference):
        base = field(reference[0])
        band = abs(base) < 7.0
        band[:, :9, :] = band[:, -9:, :] = False
        band[:, :, :9] = band[:, :, -9:] = False
        self.band = band
        self.zero = base[band]
        self.jac = np.array(
            [
                (field(plus)[band] - field(minus)[band]) * 0.5 / d
                for plus, minus, d in zip(
                    reference[1::2], reference[2::2], DELTA, strict=True
                )
            ]
        ).T
        if np.linalg.cond(self.jac) > 120.0:
            raise ValueError("Reference views insufficiently constrain camera pose")

    def delta(self, residual, scale):
        weights = np.ones_like(residual)
        for _ in range(5):
            step = np.linalg.lstsq(
                self.jac * weights[:, None], residual * weights, rcond=None
            )[0]
            weights = 1.0 / np.sqrt(1.0 + ((self.jac @ step - residual) / scale) ** 2)
        return step

    def solve(self, observed, render):
        """Refine the silhouette fit twice. Third image is for rejection only."""
        if len(observed) != 3 or any(
            np.array_equal(observed[i], observed[j])
            for i, j in ((0, 1), (0, 2), (1, 2))
        ):
            raise ValueError("Three distinct empty-hand views required")
        y = field(observed[:2])[self.band]
        fit = self.delta(y - self.zero, 0.75)
        for i in range(3):
            if np.any(abs(fit) > [2.0, 2.0, 2.0, 1.2, 1.2, 1.2, 2.5]):
                raise ValueError("Outside local fitting region")
            if i == 2:
                break
            image = render(fit, i)
            fit += self.delta(y - field(image)[self.band], 0.60)
        validation = render(fit, 2)
        errors = distance(observed[2], validation)
        if not errors or errors["mean_clipped_px"] > 0.65 or errors["p90_px"] > 1.5:
            raise ValueError("Held-out pose mismatch")
        return fit, errors


def references(reader, q):
    offsets = [np.zeros(7)] + [
        v * d * sign
        for d, v in zip(DELTA, np.eye(7), strict=True)
        for sign in (1.0, -1.0)
    ]
    return np.stack([capture(reader, q[:2], offset) for offset in offsets])


def tests():
    for i, a in enumerate((1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 1.0)):
        yield "axis" + str(i), np.eye(7)[i] * a, 0.0
    rng = np.random.default_rng(314)
    for i in range(12):
        yield (
            "mixed" + str(i),
            rng.uniform(-0.7, 0.7, 7) * np.r_[0.5, 0.5, 0.6, 0.35, 0.35, 0.55, 0.7],
            0.0,
        )
    for i in range(6):
        yield (
            "encoder" + str(i),
            rng.uniform(-0.7, 0.7, 7) * np.r_[0.5, 0.5, 0.6, 0.35, 0.35, 0.55, 0.7],
            0.004,
        )


def external(images):
    """Fit an already captured three-pose set. Never command the hand."""
    reader = Reader(booth())
    q = poses()
    try:
        with np.load(OUT / (NAME + ".npz")) as src:
            fit = ContourFit(src["reference"])

        def render(x, i):
            return capture(reader, q[:2], x) if i < 2 else capture(reader, q[2:], x)[0]

        x, error = fit.solve(images, render)
    finally:
        reader.close()
    print(
        json.dumps(
            {
                "candidate": x.tolist(),
                "units": UNITS,
                "validation": error,
                "scope": "offline candidate, requires independent physical verification",
            },
            indent=2,
        )
    )


def quality(photos, hands, truth, adjustment=None):
    obs = sweep(list(zip(photos, hands, strict=True)), O, correction=adjustment)
    if not obs["accepted"]:
        return {"accepted": False, "reason": obs["reason"]}
    err = (obs["surface_m"] - truth) * 1e3
    return {
        "accepted": True,
        "norm_mm": float(np.linalg.norm(err)),
        "height_mm": float(err[2]),
    }


def benchmark(saved=None):
    q = poses()
    with np.load(OUT / "scanpick.npz") as z:
        coin = z["qpos"][np.array(LOOK) * 4]
    m = model(True, surface_mm=RAISE)
    hands = [palm_pose(m, v[:58]) for v in coin]
    truth = coin[0, 58:61] - [0.0, 0.0, 0.00105]
    data = {}
    rows = []
    if saved is None:
        hand = Reader(booth())
        moving = Reader(m)
    rng = np.random.default_rng(671)
    try:
        reference = references(hand, q) if saved is None else saved["reference"]
        data["reference"] = reference
        fitter = ContourFit(reference)
        for key, true, sigma in tests():
            entry = {"name": key, "mount": true.tolist(), "encoder_sd_rad": sigma}
            noisy = q.copy()
            if sigma:
                noisy[:, HAND] += rng.normal(0.0, sigma, (len(q), len(HAND)))
            calib = capture(hand, noisy, true) if saved is None else saved[key]
            rgb = capture(moving, coin, true) if saved is None else saved[key + "_rgb"]
            data[key] = calib
            data[key + "_rgb"] = rgb
            entry["preflight"] = compare(reference[0], calib[:2])["aligned"]

            def render(est, i, key=key):
                tag = key + "_fit" + str(i)
                if saved is not None:
                    np.testing.assert_allclose(
                        est, saved[tag + "_x"], atol=1.0e-10, rtol=0.0
                    )
                    return saved[tag]
                data[tag + "_x"] = est.copy()
                data[tag] = (
                    capture(hand, q[:2], est) if i < 2 else capture(hand, q[2:], est)[0]
                )
                return data[tag]

            # The optical fit never sees the coin. Only the independent
            # evaluation below receives its images and reference center.
            try:
                adjustment, err = fitter.solve(calib, render)
            except ValueError as exc:
                entry["refused"] = str(exc)
                entry["after"] = {"accepted": False}
            else:
                entry.update(
                    estimate=adjustment.tolist(),
                    held_out=err,
                    after=quality(rgb, hands, truth, adjustment),
                )
            entry["before"] = quality(rgb, hands, truth)
            rows.append(entry)
            print(key, entry["preflight"], entry["before"], entry["after"], flush=True)
        rejects = []
        examples = data["axis0"]
        for name, im in (
            ("blank", np.zeros_like(examples)),
            ("stale", examples[[0, 0, 2]]),
            ("wrong_holdout", examples[[0, 1, 0]]),
        ):

            def wrong(x, i):
                return (
                    data["axis0_fit" + str(i)]
                    if saved is None
                    else saved["axis0_fit" + str(i)]
                )

            try:
                fitter.solve(im, wrong)
            except ValueError:
                rejects.append(name)
        assert len(rejects) == 3
    finally:
        if saved is None:
            hand.close()
            moving.close()
    totals = {}
    for group, subset in (("exact", rows[:19]), ("encoder", rows[19:])):
        totals[group] = {
            "count": len(subset),
            "preflight_accepted": sum(v["preflight"] for v in subset),
        }
        for stage in ("before", "after"):
            accepted = [v[stage] for v in subset if v[stage]["accepted"]]
            errors = [v["norm_mm"] for v in accepted]
            depth = [abs(v["height_mm"]) for v in accepted]
            totals[group][stage] = {
                "accepted": len(accepted),
                "median_3d_mm": float(np.median(errors)) if errors else None,
                "max_3d_mm": max(errors, default=None),
                "max_height_mm": max(depth, default=None),
            }
    return {
        "origin": "simulation",
        "units": UNITS,
        "rejections": rejects,
        "stats": totals,
        "cases": rows,
    }, data


def control(test):
    from magic_record import physical
    from nail_coin import perform

    key, mount, estimate = test

    def bias(m):
        change_camera(m, np.asarray(mount))

    row = {"key": key, "corrected": estimate is not None}
    try:
        m, r, data, _ = perform(
            scan=True, surface_mm=RAISE, correction=estimate, optics=bias
        )
    except ValueError as exc:
        if not any(
            k in str(exc)
            for k in ("Unreliable scan", "lift confirmation", "Coin missing")
        ):
            raise
        row.update(passed=False, reason=str(exc))
    else:
        check = physical(m, r)
        row.update(
            passed=check["actuator_checks"] and data["passed"],
            height_mm=data["height_error_mm"],
            final_mm=data["placement_error_mm"],
            lift_mm=data["lift_mm"],
            contacts=data["contacts"],
            state_sha256=check["state_sha256"],
        )
    print(key, row["corrected"], row["passed"], flush=True)
    return row


def combinations(rows):
    for row in rows:
        if row["encoder_sd_rad"]:
            continue
        yield row["name"], row["mount"], None
        if "estimate" in row:
            yield row["name"], row["mount"], row["estimate"]


def verify():
    archive = json.loads((OUT / (NAME + ".json")).read_text())
    assert archive["origin"] == "simulation"
    for expected, item in zip(tests(), archive["cases"], strict=True):
        key, offset, sigma = expected
        assert (key, offset.tolist(), sigma) == (
            item["name"],
            item["mount"],
            item["encoder_sd_rad"],
        )
    trials = json.loads((OUT / "alignment_trials.json").read_text())
    for expected, item in zip(combinations(archive["cases"]), trials, strict=True):
        assert (expected[0], expected[2] is not None) == (
            item["key"],
            item["corrected"],
        )
    for flag in (False, True):
        subset = [r for r in trials if r["corrected"] == flag]
        print(
            "Optical correction",
            flag,
            sum(r["passed"] for r in subset),
            "/",
            len(subset),
        )


def record(check=False):
    file = OUT / (NAME + ".npz")
    if check:
        with np.load(file) as z:
            results, _ = benchmark(z)
    else:
        results, data = benchmark()
        np.savez_compressed(file, **data)
    text = json.dumps(results, allow_nan=False, indent=2) + "\n"
    if check:
        assert file.with_suffix(".json").read_text() == text
    else:
        file.with_suffix(".json").write_text(text)
    print(results["stats"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current", nargs=3, metavar=("OPEN", "CLOSED", "PINCH"))
    parser.add_argument("--trials", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--workers", type=int, default=5)
    opts = parser.parse_args()
    if opts.current:
        external(np.stack(load(opts.current)))
    elif opts.trials:
        if not opts.check:
            inputs = json.loads((OUT / (NAME + ".json")).read_text())["cases"]
            with ProcessPoolExecutor(opts.workers) as pool:
                rows = list(pool.map(control, combinations(inputs)))
            (OUT / "alignment_trials.json").write_text(
                json.dumps(rows, allow_nan=False, indent=2) + "\n"
            )
        verify()
    else:
        record(opts.check)
