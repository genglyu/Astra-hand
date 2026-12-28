"""Export the verified RGB+joint controllers and their raw replay inputs."""

import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
from hand import ROOT
from optics import RIG
from pen_again import AGAIN_ENC, AGAIN_FRAMES
from pen_balance import EXPOSURES, READS
from pen_condition import PHOTOS, READINGS
from pen_judge import EDGE
from pen_lab import BASE, U0
from pen_policy import GATES
from pen_protocol import checksum, dump
from pen_short import BAL
from spin_camera import BANDS_MM, VIEW
from toss_hold import FRAMES, LAND_GATES
from toss_lab import SHIFT, SIDE


def archive(target):
    with zipfile.ZipFile(BASE / (target.name + ".zip"), "w", zipfile.ZIP_DEFLATED) as f:
        for p in sorted(target.iterdir()):
            if p.is_file() and p.suffix in (".md", ".npz", ".py", ".json"):
                f.write(p, target.name + "/" + p.name)


def export():
    folder = ROOT / "deploy/pen_vision"
    folder.mkdir(exist_ok=True, parents=True)
    for name in (
        "pen_policy",
        "pen_runtime",
        "spin_camera",
        "pen_balance",
        "pen_again",
        "pen_condition",
        "pen_response",
        "toss_response",
        "toss_id",
        "toss_hold",
        "toss_policy",
        "toss_anchor",
        "flight_estimator",
        "palm_runtime",
        "vision_runtime",
        "toss_predict",
    ):
        shutil.copyfile(ROOT / "scripts" / (name + ".py"), folder / (name + ".py"))
    shutil.copyfile(EDGE, folder / "spin.npz")
    shutil.copyfile(ROOT / "models/pen_toss_anchor.npz", folder / "catch.npz")
    shutil.copyfile(ROOT / "models/pen_resume.npz", folder / "restart.npz")
    shutil.copyfile(ROOT / "models/pen_toss_land.npz", folder / "landing.npz")
    for src, dst in (
        ("pen_toss_chain", "chain"),
        ("pen_complete", "complete"),
        ("pen_toss_read", "readout"),
    ):
        shutil.copyfile(ROOT / "models" / (src + ".npz"), folder / (dst + ".npz"))
    with np.load(folder / "readout.npz") as f:
        assert str(f["policy_sha256"]) == checksum(folder / "chain.npz")
    net = dict(np.load(BAL))
    np.savez_compressed(
        folder / "balance.npz",
        **{k: v for k, v in net.items() if k.startswith("both_") or k == "probe"},
    )
    spins = []
    throws = []
    restarts = []
    catches = []
    chains = []
    complete = []
    for s in [-1, 1]:
        complete.append(dict(np.load(BASE / f"unknown/full/opposite_{s:+d}.npz")))
        for mode in ("feedback", "partial"):
            chains.append(dict(np.load(BASE / f"field/{mode}/opposite_{s:+d}.npz")))
        for i in range(3):
            d = dict(np.load(BASE / f"early/sample_opposite_{s:+d}_{i}.npz"))
            assert len(d["approach"]) == 80
            spins.append(d)
        throws.append(dict(np.load(BASE / f"anchor/adaptive/opposite_0_{s:+d}.npz")))
        restarts.append(dict(np.load(BASE / f"retry/carry/opposite_{s:+d}.npz")))
        catches.append(
            dict(np.load(BASE / f"landing/nominal_feedback/opposite_{s:+d}.npz"))
        )
    np.savez_compressed(
        folder / "chain_inputs.npz",
        **{k: [d[k] for d in chains] for k in ("rgb", "encoders")},
    )
    np.savez_compressed(
        folder / "complete_inputs.npz",
        **{k: [d[k] for d in complete] for k in ("pre_rgb", "pre_e", "rgb", "e")},
    )
    np.savez_compressed(
        folder / "restart_inputs.npz",
        **{
            k: [d[k] for d in restarts]
            for k in (
                "early_rgb",
                "early_encoders",
                "rgb",
                "encoders",
                "extra_rgb",
                "extra_q",
            )
        },
    )
    np.savez_compressed(
        folder / "landing_inputs.npz",
        **{k: [d[k] for d in catches] for k in ("rgb", "encoders")},
    )
    np.savez_compressed(
        folder / "turn_inputs.npz",
        **{
            k: [d[k] for d in spins]
            for k in ("early_rgb", "early_encoders", "rgb", "encoders")
        },
        new_pen=np.arange(6) % 3 == 0,
    )
    np.savez_compressed(
        folder / "throw_inputs.npz",
        **{k: [d[k] for d in throws] for k in ("rgb", "encoders")},
    )
    np.savez_compressed(
        folder / "reference.npz",
        turn=[np.vstack([np.tile(U0, (40, 1)), d["commands"]]) for d in spins],
        catch=[d["commands"] for d in throws],
        restart=[d["commands"] for d in restarts],
        landing=[d["commands"] for d in catches],
        chain=[d["commands"] for d in chains],
        complete=[d["commands"] for d in complete],
    )
    basic = ROOT / "deploy/pen_edge"
    meta = json.loads((basic / "interface.json").read_text())

    def lens(i, offset):
        cam = RIG[i]
        return {
            "position_in_hand_m": (np.asarray(cam.pos) + offset).tolist(),
            "hand_to_camera_rotation": cam.basis.tolist(),
            "focal_px": cam.focal,
            "center_px": [240, 180],
            "axes": "right, down, forward",
        }

    meta.update(
        complete={
            "encoder_ms": READINGS.tolist(),
            "exposure_ms": [-20, *PHOTOS[1:].tolist()],
            "internal_index_ms": PHOTOS.tolist(),
            "gates_ms": GATES.tolist(),
            "attempts": 3,
            "attempt_ms": 3360,
            "sha256": checksum(folder / "complete.npz"),
            "memory_order": [
                "mass_g",
                "offset_mm",
                "sliding_coefficient",
                "radius_of_gyration_mm",
            ],
        },
        chain={
            "gates_ms": LAND_GATES,
            "exposure_ms": FRAMES,
            "sensor_age_min_ms": 20,
            "reference_motor_lag_ms": 6,
            "ready_ms": 340,
            "cycle_ms": 760,
            "sha256": checksum(folder / "chain.npz"),
            "readout_sha256": checksum(folder / "readout.npz"),
            "readout_used_by_controller": False,
        },
        restart={
            "encoder_ms": AGAIN_ENC.tolist(),
            "exposure_ms": AGAIN_FRAMES.tolist(),
            "attempts": 3,
            "gap_ms": 0,
            "sha256": checksum(folder / "restart.npz"),
        },
        landing={
            "gates_ms": LAND_GATES,
            "exposure_ms": FRAMES,
            "sha256": checksum(folder / "landing.npz"),
        },
        turn_camera=lens(VIEW, 0.0),
        catch_camera=lens(SIDE, SHIFT),
        bands_mm=BANDS_MM.tolist(),
        turn_prelude={
            "ms": 80,
            "exposure_ms": EXPOSURES.tolist(),
            "encoder_ms": READS.tolist(),
            "instructions": "Preshot is stationary. Use the +60 ms exposure again for t=0 in the 3360 ms rotation.",
        },
        catch={
            "ready_ms": 340,
            "cycle_ms": 760,
            "exposure_ms": [-20, 20, 60],
            "encoder_ms": [0, 80],
            "gates_ms": [0, 80],
        },
        balance_sha256=checksum(folder / "balance.npz"),
        catch_sha256=checksum(folder / "catch.npz"),
    )
    dump(folder / "interface.json", meta)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    env.pop("PYTHONPATH", None)
    for target, entry in [(basic, "pen_runtime.py"), (folder, "vision_runtime.py")]:
        archive(target)
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as t:
            with zipfile.ZipFile(BASE / (target.name + ".zip")) as f:
                f.extractall(t)
            cmd = [sys.executable, "-B", entry]
            if target == basic:
                cmd += ["--repeats", "1"]
            result = json.loads(
                subprocess.check_output(
                    cmd, cwd=Path(t) / target.name, env=env, text=True
                )
            )
            if target == folder:
                assert result["numpy_only"]
                dump(folder / "verified.json", result)
            else:
                assert result["no_dynamics_or_torch"]
            print(target.name, result.get("max_abs_rad", result.get("timings")))
    archive(folder)


if __name__ == "__main__":
    export()
