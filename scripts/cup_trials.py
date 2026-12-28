"""Paired table offsets, observation failures and sensitivity of the stack."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from cup_vision import masks, register, wrist_read
from magic_cups import IMAGES, NAME, perform
from magic_cups_model import FAR, NEAR, UP, model
from magic_model import OUT
from magic_record import physical
from magic_vision import palm_pose


def jobs():
    yield "nominal", True, {}
    for suffix, params in [
        ("finer", {"dt": 0.00025}),
        ("light", {"density": 850.0}),
        ("heavy", {"density": 1220.0}),
        ("slick", {"pad": 1.35, "friction_pad": 0.56}),
        ("drier", {"friction_pad": 1.04}),
        ("slide", {"mu": 0.11}),
        ("sticky", {"mu": 0.35}),
        ("soft_grip", {"pad": 0.85}),
        ("spin1", {"spin": [5.0, -8.0]}),
        ("spin2", {"spin": [-8.0, 9.0]}),
        ("offcenter", {"ball_shift": [4.0, -2.0]}),
        ("heavier_ball", {"ball": 0.0026}),
    ]:
        yield suffix, True, params
    rng = np.random.default_rng(215)
    for i in range(12):
        radius = (1.5, 3.0, 4.5)[i // 4]
        a, b = rng.uniform(0.0, 2.0 * np.pi, 2)
        spec = {"offset_mm": [[radius * np.cos(t), radius * np.sin(t)] for t in (a, b)]}
        for head in (False, True):
            yield f"shift_{i}", head, spec


def run_case(job):
    tag, head, spec = job
    config = dict(spec)
    offsets = config.pop("offset_mm", [[0.0, 0.0], [0.0, 0.0]])
    near, far = [
        origin + UP[:, :2] @ np.array(x) * 0.001
        for x, origin in zip(offsets, (NEAR, FAR), strict=True)
    ]
    row = {"name": tag, "head": head, "spec": spec}
    try:
        m, tr, data, _ = perform(
            register_head=head, watch=False, near=near, far=far, **config
        )
    except ValueError as e:
        if not any(
            t in str(e) for t in ("registration", "cup contours", "verify the ball")
        ):
            raise
        row.update(passed=False, reason=str(e))
    else:
        checks = physical(m, tr)
        row.update(
            passed=bool(data["passed"] and checks["actuator_checks"]),
            registration_mm=data["registration_mm"],
            final_mm=data["final_base_error_mm"],
            lift_mm=data["pair_lift_mm"],
            peak_n=data["peak_digit_load_n"],
            tilt_deg=data["tilt_peak_deg"],
            pitch_mm=data["nested_pitch_end_mm"],
            ball_drift_mm=data["upper_ball_relative_drift_mm"],
            unwanted=data["unwanted_contact_steps"],
            actuator_checks=checks["actuator_checks"],
            peak_overlap_mm=checks["peak_overlap_mm"],
            state_sha256=checks["state_sha256"],
        )
    print(
        tag,
        head,
        row["passed"],
        round(row.get("peak_n", -1.0), 3),
        round(row.get("final_mm", -1.0), 3),
        flush=True,
    )
    return row


def occlusions():
    m = model()
    failures = []
    with np.load(OUT / (NAME + ".npz")) as src:
        image = src["before"]
        for flag in masks(image):
            im = image.copy()
            im[flag] = 0
            try:
                register(im, src["before_R"], src["before_org"])
            except ValueError as ex:
                failures.append(str(ex))
        stamp = IMAGES["reveal"]
        palm = palm_pose(m, src["qpos"][stamp * 2])
        rgb = src["wrist_reveal"]
        blue, red = masks(rgb)
        _y, x = np.nonzero(red)
        remove = [red, red & (np.arange(rgb.shape[1]) < x.mean()), blue]
        for j, mask in enumerate(remove):
            im = rgb.copy()
            im[mask] = 0
            result = wrist_read(im, palm, NEAR, "reveal")
            k = "ball" if j < 2 else "cup"
            if not result[k]["accepted"]:
                failures.append(k + " unavailable")
    assert len(failures) == 5
    return failures


def check():
    rows = json.loads((OUT / "cup_trials.json").read_text())
    assert rows["refusals"] == occlusions()
    tests = rows["trials"]
    for row, (tag, head, params) in zip(tests, jobs(), strict=True):
        assert (row["name"], row["head"], row["spec"]) == (tag, head, params)
    orig = json.loads((OUT / (NAME + ".json")).read_text())
    assert tests[0]["state_sha256"] == orig["state_sha256"] and tests[0]["passed"]
    for h in (False, True):
        group = [a for a in tests if a["head"] == h and a["name"].startswith("shift")]
        print(
            "head" if h else "fixed", sum(a["passed"] for a in group), "/", len(group)
        )


def record(workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(run_case, jobs()))
    data = {"trials": rows, "refusals": occlusions()}
    (OUT / "cup_trials.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    check()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    if args.check:
        check()
    else:
        record(args.workers)
