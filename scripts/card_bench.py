"""Run a real friction measurement or summarise condition-matched repetitions."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from card_data import Invalid, require, save, write
from card_gauge import analyze, reject, run

GROUP = (
    "origin",
    "method",
    "interface",
    "material_id",
    "condition_id",
    "face_pair",
    "direction",
    "pass",
)
SCENES = ("incline", "sled", "pinch")
INTERFACES = ("card_card", "pad_card", "case_card", "nail_card")


def init(folder, method, interface="card_card", pads="optical"):
    """Create a new template. Unknown calibration numbers start as null."""
    require(
        not folder.exists() or not any(folder.iterdir()),
        "Use a new or empty folder to protect existing recordings",
    )
    require(
        method != "pinch" or interface == "card_card",
        "Use a single-interface sled to measure the surface of a finger or case",
    )
    cfg = {
        "origin": "measured",
        "method": method,
        "interface": interface,
        "material_id": "",
        "condition_id": "",
        "specimen_id": "",
        "face_pair": "",
        "direction": "long",
        "pass": 1,
        "temperature_c": None,
        "humidity_pct": None,
        "video": "camera.mp4",
        "camera_lag_ms": 0.0,
        "video_start_s": 0.0,
        "dot_spacing_mm": {"rail": 50.0, "a": 16.0, "b": 16.0},
        "regions_px": {},
        "marker_offsets_mm": {},
    }
    columns = ["time_s", "a_mm", "b_mm", "valid"]
    files = {}
    if method == "incline":
        cfg.update(initial_angle_deg=0.0)
        columns.append("angle_deg")
    else:
        cfg.update(speed_mm_s=None)
        if method == "sled":
            files["pull"] = ["time_s", "pull_n", "saturated"]
            cfg.update(sled_g=None, pull_up_deg=0.0, tare_n=None, pull_lag_ms=None)
        if method == "pinch":
            cfg.update(
                sources=["joint", "tactile"],
                pads=pads,
                mass_a_g=None,
                mass_b_g=None,
                gravity_t_m_s2=9.81,
                gravity_n_m_s2=0.0,
                joint_lag_ms=None,
                tactile_lag_ms=None,
                encoder_lag_ms=None,
                geometry={
                    "a_tip_mm": None,
                    "b_tip_mm": None,
                    "compression_a": None,
                    "tangent": None,
                },
            )
            columns.extend(["pad_a_mm", "pad_b_mm"])
            for k in ("tactile", "joint"):
                files[k] = [
                    "time_s",
                    "a_normal_n",
                    "a_tangent_n",
                    "b_normal_n",
                    "b_tangent_n",
                    "saturated",
                ]
            joints = [
                f"right_{name}"
                for name in (
                    "thumb_CMC_FE",
                    "thumb_CMC_AA",
                    "thumb_MCP_FE",
                    "thumb_MCP_AA",
                    "thumb_IP",
                    "index_MCP_FE",
                    "index_MCP_AA",
                    "index_PIP",
                    "index_DIP",
                )
            ]
            files["encoders"] = ["time_s", *[name + "_rad" for name in joints]]
            files["torques"] = (
                files["encoders"]
                + [name + "_residual_nm" for name in joints]
                + ["saturated"]
            )
    files["vision"] = columns
    for k, fields in files.items():
        write(folder / (k + ".template.csv"), {f: [] for f in fields})
    save(folder / "config.json", cfg)
    print("Template", folder)


def measure(folder, replace=False):
    cfg = json.loads((folder / "config.json").read_text())
    video = (folder / cfg.get("video", "camera.mp4")).is_file()
    torque = "joint" in cfg.get("sources", []) and (folder / "torques.csv").is_file()
    # Check both destinations before modifying either one.
    for enabled, target in ((video, "vision.csv"), (torque, "joint.csv")):
        if enabled and not replace:
            require(
                not (folder / target).exists(),
                target + " exists. Use --replace only on the same recording.",
            )
    try:
        if video:
            from card_tracking import track

            track(folder, replace)
        if torque:
            from card_wrench import convert

            convert(folder, replace)
    except (
        ValueError,
        TypeError,
        KeyError,
        FileNotFoundError,
        subprocess.CalledProcessError,
    ) as err:
        reject(folder, err)
        raise Invalid(str(err)) from err
    return run(folder)


def summary(data):
    by_sample = {}
    for specimen, value in data:
        by_sample.setdefault(specimen, []).append(value)
    means = np.array([np.median(v) for v in by_sample.values()])
    r = {
        "measurements": len(data),
        "independent_pairs": len(means),
        "median": float(np.median(means)),
        "range": np.percentile(means, [0, 100]).tolist(),
    }
    if len(means) >= 3:
        # Resample independent specimens, never the frames within one slip.
        rng = np.random.default_rng(381916)
        sim = rng.choice(means, size=(10000, len(means)), replace=True)
        r.update(
            bootstrap_95=np.percentile(np.median(sim, axis=1), [2.5, 97.5]).tolist()
        )
    return r


def combine(folders, out):
    paths = sorted({folder.resolve() for folder in folders})
    groups = {}
    for folder in paths:
        cfg = json.loads((folder / "config.json").read_text())
        require(
            cfg.get("specimen_id") and all(cfg.get(k) for k in GROUP),
            f"{folder}: fill specimen_id plus {', '.join(GROUP)} before combining",
        )
        key = tuple(cfg[k] for k in GROUP)
        bucket = groups.setdefault(key, [])
        specimen = cfg["specimen_id"]
        try:
            estimate = folder / "estimate.json"
            if estimate.is_file():
                result = json.loads(estimate.read_text())
                # A failed decode can leave old tracking or torque tables.
                require(
                    result.get("status") != "rejected",
                    result.get("reason", "Re-run measurement"),
                )
            r, _ = analyze(folder)
            item = {
                k: r[k]
                for k in (
                    "status",
                    "mu_static",
                    "mu_kinetic",
                    "mu_static_lower",
                    "normal_n",
                    "speed_mm_s",
                    "resolution_warning",
                    "separate_peak_resolved",
                )
                if k in r
            }
        except Invalid as error:
            item = {"status": "rejected", "reason": str(error)}
        for k in ("temperature_c", "humidity_pct"):
            item[k] = cfg.get(k)
        bucket.append(dict(sample=specimen, record=folder.name, **item))
    reports = []
    for group, items in groups.items():
        report = {"condition": dict(zip(GROUP, group, strict=True)), "records": items}
        for k in ("mu_static", "mu_kinetic"):
            readings = [(item["sample"], item[k]) for item in items if k in item]
            if readings:
                report[k] = summary(readings)
        reports.append(report)
    save(out, {"groups": reports})
    print(out, len(paths), "trials,", len(reports), "separate conditions")
    return reports


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    make = sub.add_parser("init")
    make.add_argument("folder", type=Path)
    make.add_argument("--method", choices=SCENES, required=True)
    make.add_argument("--interface", choices=INTERFACES, default="card_card")
    make.add_argument("--pads", choices=("optical", "encoders"), default="optical")
    driver = sub.add_parser("measure")
    driver.add_argument("folder", type=Path)
    driver.add_argument("--replace", action="store_true")
    group = sub.add_parser("combine")
    group.add_argument("folders", nargs="+", type=Path)
    group.add_argument("--out", type=Path, required=True)
    args = vars(p.parse_args())
    try:
        {"init": init, "measure": measure, "combine": combine}[args.pop("action")](
            **args
        )
    except (Invalid, TypeError, KeyError, FileNotFoundError, ValueError) as error:
        p.error(str(error))


if __name__ == "__main__":
    main()
