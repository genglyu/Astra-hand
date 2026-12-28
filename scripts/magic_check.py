"""Rebuild demonstration commands and verify archived poses and detections."""

import argparse
import json
import subprocess

import numpy as np
from magic_model import OUT

DUAL = ("passleft", "passright", "dualleft", "dualright", "roundtrip")
ACTION = DUAL + (
    "rise",
    "guidedrise",
    "wristrise",
    "drop",
    "leveldrop",
    "wristdrop",
    "delayed",
    "catchdrop",
    "lowdrop",
    "peekdrop",
    "widedrop",
    "palmdrop",
    "cups",
    "pinch",
    "nailpick",
    "edgepick",
    "scanpick",
)
WRIST = (
    "wristdrop",
    "delayed",
    "catchdrop",
    "lowdrop",
    "peekdrop",
    "widedrop",
    "palmdrop",
    "wristrise",
    "cups",
    "nailpick",
    "edgepick",
    "scanpick",
)


def verify_photos(*, dual_only=False):
    """Rerender every wrist exposure independently from the saved joint tapes."""
    import wrist_mount
    import wrist_timing
    from magic_cups import IMAGES
    from magic_render import assembly
    from wrist_sensor import CAM, LEFT_CAM, Reader
    from wrist_transfer import TASKS

    for name in () if dual_only else WRIST:
        m, _ = assembly(name)
        reader = Reader(m)
        count = 0
        try:
            with np.load(OUT / (name + ".npz")) as src:
                q = src["qpos"]
                step = round(0.001 / float(src["dt"]))
                for key in src.files:
                    if not key.startswith("wrist_"):
                        continue
                    suffix = key.removeprefix("wrist_")
                    ms = IMAGES[suffix] if name == "cups" else int(suffix)
                    np.testing.assert_array_equal(
                        reader.read(q[ms * step]), src[key], err_msg=f"{name}: {key}"
                    )
                    count += 1
        finally:
            reader.close()
        assert count > 0
        print(name, count, "wrist RGB exposures verified", flush=True)
    for name in DUAL:
        reader = Reader(assembly(name)[0])
        try:
            with np.load(OUT / (name + ".npz")) as src:
                q = src["qpos"]
                step = round(0.001 / float(src["dt"]))
                samples = {c: set() for c in ("right", "left")}
                for key in src.files:
                    if "_rgb_" not in key:
                        continue
                    side, suffix = key.split("_rgb_")
                    ms = int(suffix)
                    samples[side].add(ms)
                    reader.camera = LEFT_CAM if side == "left" else CAM
                    np.testing.assert_array_equal(
                        reader.read(q[ms * step]), src[key], err_msg=f"{name}: {key}"
                    )
                assert (
                    samples["left"] == samples["right"] and len(samples["left"]) >= 15
                )
        finally:
            reader.close()
        print(name, len(samples["left"]), "paired RGB views verified", flush=True)
    if dual_only:
        return
    with np.load(OUT / "wrist_transfer.npz") as src:
        for name in TASKS:
            reader = Reader(assembly(name, low=True)[0])
            try:
                q = src[name + "_pose_1ms"]
                prefix = name + "_wrist_"
                keys = [k for k in src.files if k.startswith(prefix)]
                assert keys
                for key in keys:
                    suffix = key.removeprefix(prefix)
                    ms = IMAGES[suffix] if name == "cups" else int(suffix)
                    np.testing.assert_array_equal(
                        reader.read(q[ms]), src[key], err_msg=key
                    )
            finally:
                reader.close()
            print(name, len(keys), "low mount exposures verified", flush=True)
    wrist_mount.record(check=True, photos=True)
    wrist_timing.record(check=True, photos=True)


def media(*, dual_only=False):
    from PIL import Image

    required = (*DUAL, "dual_hands")
    secondary = (
        "catch_views",
        "blind_views",
        "catchdrop",
        "lowdrop",
        "peekdrop",
        "palmdrop",
        "scan_views",
        "wristrise",
        "pickup_views",
        "wrist",
        "cups",
        "pinch_forces",
    )
    for key in required if dual_only else required + secondary:
        assert (OUT / (key + ".mp4")).is_file(), key
    for img in OUT.rglob("*.png"):
        with Image.open(img) as src:
            src.verify()
    for path in sorted(OUT.rglob("*.mp4")):
        if path.stem.endswith(".part") or (dual_only and path.stem not in required):
            continue
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-xerror",
                "-threads",
                "3",
                "-i",
                str(path),
                "-f",
                "null",
                "-",
            ],
            check=True,
        )
        if path.stem == "dual_hands":
            meta = subprocess.check_output(
                [
                    "ffprobe",
                    "-loglevel",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=width,height,r_frame_rate,nb_frames",
                    "-of",
                    "json",
                    str(path),
                ]
            )
            stream = json.loads(meta)["streams"][0]
            assert (
                stream["width"],
                stream["height"],
                stream["r_frame_rate"],
                int(stream["nb_frames"]),
            ) == (1600, 900, "50/1", 1565)
        if path.stem in ACTION:
            stats = json.loads(path.with_suffix(".json").read_text())
            if "time_s" in stats:
                raw = subprocess.check_output(
                    [
                        "ffprobe",
                        "-loglevel",
                        "error",
                        "-select_streams",
                        "v:0",
                        "-show_entries",
                        "stream=width,height,r_frame_rate,nb_frames",
                        "-of",
                        "json",
                        str(path),
                    ]
                )
                info = json.loads(raw)["streams"][0]
                fps = 25 if path.stem in ("wristdrop", "wristrise") else 50
                # The illustrated case movie holds the first and last frames.
                extra = 22 if path.stem == "wristrise" else 0
                assert (
                    info["width"] == 1600
                    and info["height"] == 900
                    and info["r_frame_rate"] == f"{fps}/1"
                )
                assert (
                    int(info["nb_frames"])
                    == len(range(0, round(stats["time_s"] * 1000), 1000 // fps)) + extra
                )
        print(path.relative_to(OUT), "decoded", flush=True)


def check(*, dual_only=False):
    import card_validation
    import catch_audit
    import catch_trials
    import cup_trials
    import drop_trials
    import dual_drive
    import dual_drop
    import dual_pass
    import dual_retry
    import dual_trials
    import low_trials
    import magic_cups
    import magic_drop
    import magic_feedback
    import magic_pinch
    import magic_rise
    import magic_trials
    import nail_coin
    import nail_scan
    import nail_trials
    import palm_drop
    import palm_trials
    import pass_compare
    import pass_trials
    import peek_trials
    import pinch_audit
    import pinch_trials
    import return_study
    import rim_coin
    import rim_trials
    import roundtrip
    import roundtrip_trials
    import t800_dual
    import t800_urdf
    import transfer_pose
    import transfer_trials
    import wrist_align
    import wrist_clearance
    import wrist_drop
    import wrist_export
    import wrist_fixed
    import wrist_mount
    import wrist_peek
    import wrist_preflight
    import wrist_repeat
    import wrist_rise
    import wrist_stress
    import wrist_timing
    import wrist_transfer
    import wrist_validate

    for name in DUAL if dual_only else ACTION:
        assert (OUT / (name + ".npz")).is_file(), name
    t800_dual.compare()
    t800_dual.mapping(check=True)
    t800_urdf.export(check=True)
    for side in ("left", "right"):
        dual_drop.record(side, check=True)
        dual_pass.record(side, check=True)
    dual_trials.record(check=True)
    pass_trials.record(check=True)
    pass_compare.record(check=True)
    roundtrip.record(check=True)
    roundtrip_trials.record(check=True)
    return_study.record(check=True)
    dual_retry.record(check=True)
    dual_drive.record(check=True)
    wrist_clearance.record(check=True, dual_only=dual_only)
    if dual_only:
        print(len(DUAL), "dual Wave motion tapes verified", flush=True)
        return
    wrist_preflight.record(check=True)
    wrist_preflight.record(check=True, nails=True)
    wrist_preflight.record(check=True, low=True)
    wrist_preflight.record(check=True, nails=True, low=True)
    wrist_transfer.record(check=True)
    transfer_trials.record(check=True)
    transfer_pose.record(check=True)
    magic_pinch.record(check=True)
    pinch_trials.check()
    pinch_audit.run(check=True)
    card_validation.validate(check=True)
    magic_rise.record(check=True)
    magic_rise.record(check=True, adaptive=True)
    magic_trials.check()
    magic_feedback.check()
    magic_drop.record(check=True)
    magic_drop.record(check=True, level=True)
    drop_trials.check()
    wrist_drop.record(check=True)
    wrist_drop.record(check=True, delayed=True)
    wrist_stress.record(check=True)
    for wide in (True, False):
        palm_drop.record(check=True, wide=wide)
        palm_trials.check(wide=wide)
    wrist_peek.record(check=True)
    peek_trials.check()
    wrist_peek.record(check=True, follow=True)
    wrist_peek.record(check=True, low=True)
    catch_trials.check()
    low_trials.check()
    catch_audit.audit(check=True)
    catch_audit.audit(low=True, check=True)
    wrist_mount.record(check=True)
    wrist_timing.record(check=True)
    wrist_export.record(check=True)
    wrist_rise.record(check=True)
    wrist_rise.check_trials()
    wrist_validate.check()
    wrist_fixed.check()
    magic_cups.record(check=True)
    cup_trials.check()
    nail_coin.record(check=True)
    nail_trials.check()
    rim_coin.record(check=True)
    rim_trials.check()
    nail_scan.record(check=True)
    nail_scan.check_trials()
    wrist_align.record(check=True)
    wrist_align.verify()
    wrist_repeat.record(check=True)
    print(
        len(ACTION),
        "primary motion tapes, including free props and passive joints, verified",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--photos",
        action="store_true",
        help="Also recompute camera inputs. Use the recording rasterizer.",
    )
    p.add_argument(
        "--media",
        action="store_true",
        help="Also decode all movies and check image containers.",
    )
    p.add_argument(
        "--evidence-only",
        action="store_true",
        help="Skip dynamics, only run selected media checks.",
    )
    p.add_argument(
        "--dual",
        action="store_true",
        help="Only verify the two-Wave bimanual recordings",
    )
    args = p.parse_args()
    if not args.evidence_only:
        check(dual_only=args.dual)
    if args.photos:
        verify_photos(dual_only=args.dual)
    if args.media:
        media(dual_only=args.dual)
    if args.evidence_only and not args.photos and not args.media:
        p.error("Choose --media or --photos")
