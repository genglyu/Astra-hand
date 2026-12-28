"""Full twin-arm sensitivity trials and independent RGB rejection tests."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from coin_vision import read_coin
from magic_coin import model
from magic_drop import perform
from magic_model import OUT
from magic_record import physical
from magic_vision import palm_pose

REPORT = OUT / "drop_trials.json"
FRICTION = (
    0.25,
    0.30,
    0.35,
    0.4,
    0.45,
    0.5,
    0.55,
    0.6,
    0.65,
    0.7,
    0.75,
    0.8,
    0.85,
    0.9,
    0.95,
    1.0,
)


def jobs():
    yield "nominal", {}
    yield "4k", {"dt": 0.00025}
    yield "16k", {"dt": 0.0000625}
    for label, key, values in [
        ("mass", "mass", (0.005, 0.006, 0.009, 0.011)),
        ("friction", "mu", tuple(v for v in FRICTION if v != 0.75)),
        ("angle", "angle", (-1.0, 4.0, 7.0, 11.0, 14.0, 19.0)),
        ("bevel", "bevel", (0.2, 0.34, 0.6, 0.8)),
        ("pinch", "preload", (0.2, 0.3, 0.46, 0.6)),
        ("damping", "damping", (1.0, 1.45, 2.3)),
        ("time_constant", "ref", (0.00048, 0.0009, 0.0012)),
        ("torsion", "torsion", (0.0003, 0.0013)),
    ]:
        for v in values:
            yield f"{label}_{v:g}", {key: v}
    for v in FRICTION:
        yield f"level_{v:g}", {"level": True, "mu": v}
    for k in (4, 16):
        yield f"level_{k}k", {"level": True, "mu": 0.45, "dt": 0.001 / k}


def evaluate(job):
    name, options = job
    m, r, info, _ = perform(guard=False, **options)
    f = physical(m, r)
    info.update(
        {
            k: f[k]
            for k in (
                "actuator_checks",
                "speed_fraction",
                "peak_overlap_mm",
                "control_sha256",
                "state_sha256",
                "step_us",
            )
        }
    )
    info.update(test=name, options=options)
    info["passed"] &= info["actuator_checks"]
    print(
        name,
        info["passed"],
        info.get("free_ms", ""),
        info.get("final_center_palm_mm", ""),
        flush=True,
    )
    return info


def optical():
    m = model()
    out = {}
    with np.load(OUT / "drop.npz") as data:
        for key, ms, held in [("ready", 1160, True), ("reveal", 4370, False)]:
            q = data["qpos"][8 * ms]
            rgb = data[key]
            context = (data[key + "_R"], data[key + "_org"], palm_pose(m, q))
            test = read_coin(rgb, *context, held=held)
            assert test["accepted"]
            r, g, b = rgb.astype(float).transpose(2, 0, 1)
            y, x = np.nonzero(
                (r > 92) & (g > 0.4 * r) & (g < 0.73 * r) & (b < 0.30 * r)
            )
            for mode in ("all", "left", "right", "split"):
                image = rgb.copy()
                if mode == "all":
                    image[:] = 0
                elif mode in ("left", "right"):
                    ii = (x <= np.median(x)) == (mode == "left")
                    image[y[ii], x[ii]] = 0
                else:
                    image[y + 62, x] = image[y, x]
                result = read_coin(image, *context, held=held)
                assert not result["accepted"] and "palm_mm" not in result
                out[key + "_" + mode] = result
    return out


def check(data=None):
    r = data if data is not None else json.loads(REPORT.read_text())
    other = json.loads((OUT / "drop.json").read_text())
    assert r["optical"] == optical()
    trials = {v["test"]: v for v in r["jobs"]}
    assert list(trials) == [k for k, _ in jobs()]
    assert trials["nominal"]["state_sha256"] == other["state_sha256"]
    assert (
        trials["level_0.45"]["state_sha256"]
        == json.loads((OUT / "leveldrop.json").read_text())["state_sha256"]
    )
    for key in ("nominal", "4k", "16k"):
        assert trials[key]["passed"]
        assert trials[key]["ballistic_residual_um"] < 0.1
    for key in ("0.35", "0.45", "0.55"):
        assert (
            not trials["friction_" + key]["passed"] and trials["level_" + key]["passed"]
        )
    for mode in ("friction", "level"):
        group = [
            v
            for v in trials.values()
            if v["test"].startswith(mode + "_") and not v["test"].endswith("k")
        ]
        if mode == "friction":
            group.append(trials["nominal"])
        assert sorted(v["friction"] for v in group) == list(FRICTION)
        print(mode, sum(v["passed"] for v in group), "/", len(group))
    print(
        "Drop sensitivity", sum(v["passed"] for v in trials.values()), "/", len(trials)
    )


def run(workers=6):
    observations = optical()
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(evaluate, jobs()))
    data = {"origin": "simulation", "optical": observations, "jobs": results}
    check(data)
    REPORT.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    if args.check:
        check()
    else:
        run(args.workers)
