"""Check physical timeline, paired provenance, frame timing and H.264 decoding."""

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path


def sha(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(root, group, folder=None):
    if not __debug__:
        raise RuntimeError("Do not disable checks")
    path = (folder or root) / f"desk_{group}.mp4"
    timeline = json.loads(path.with_suffix(".json").read_text())
    assert sha(path) == timeline["sha256"]
    if folder is not None:
        original = json.loads((root / f"desk_{group}.json").read_text())
        assert sha(root / f"desk_{group}.mp4") == original["sha256"]
        assert timeline == original | {
            "sha256": sha(path),
            "original_sha256": original["sha256"],
            "encoding": "libx264 1200k two-pass, original timestamps and dimensions",
        }
    assert path.with_suffix(".jpg").is_file()
    assert timeline["speed"] == 1 and timeline["group"] == group
    sources = timeline["sources"]
    assert len(sources) == 2
    fps = timeline["fps"]
    assert fps in (25, 50)
    end = max(s["end_ms"] for s in sources)
    stamps = [*range(0, end, 1000 // fps), end]
    assert timeline["source_ms"] == stamps
    assert timeline["end_hold_frames"] == fps * 3
    assert timeline["frames"] == len(stamps) + fps * 3 - 1
    study = "grips/random" if group == "random" else "desk"
    case_group = "opposite" if group == "random" else group
    folder = root / study
    audit = json.loads((folder / "audit.json").read_text())
    assert audit["protocol_sha256"] == sha(folder / "protocol.json")
    cfg = json.loads((folder / "protocol.json").read_text())
    if group == "random":
        assert timeline["study"] == study and timeline["case_group"] == case_group
        assert cfg["seed"] == 39102853 and cfg["grip_seed"] == 39102854
        assert (
            cfg["stop_on_confidence"]
            and timeline["grip_delta_mm_deg"] == cfg["grip_delta_mm_deg"][0]
        )
    rows = [
        json.loads(line) for line in (folder / "results.jsonl").read_text().splitlines()
    ]
    scenes = []
    for s, sign in zip(sources, (-1, 1), strict=True):
        row = rows[s["id"]]
        c = row["case"]
        assert cfg["cases"][s["id"]] == c
        assert (c["group"], c["pair"], c["sign"]) == (case_group, 0, sign)
        assert s["archive"] == f"{case_group}_0_{sign:+d}.npz"
        if group == "random":
            assert s["sensor_ended"] == row["sensor_stop"]
            assert s["confirmed_success"] == row["confirmed_success"]
            assert s["min_radius"] == [z["min_radius"] for z in row["spin"]]
            first = next(e for e in row["events"] if e["state"] == "spin")
            assert s["first_probe_frames"] == first["probe_valid"]
        a = next(x for x in audit["cases"] if x["id"] == s["id"])
        assert max(a["max_error"].values()) <= 1e-9
        assert s["sha256"] == a["sha256"] == sha(folder / s["archive"])
        assert s["end_ms"] == row["elapsed_ms"] == a["duration_ms"]
        assert s["pass"] == [z["success"] for z in row["spin"]]
        assert s["sensor_stop"] == [
            e["forecast"]["approved"] and e["retained"]
            for e in row["events"]
            if e["state"] == "spin"
        ]
        scenes.append(c)
    a, b = scenes
    assert a | {"z": [a["z"][0], -a["z"][1], a["z"][2]], "sign": 1} == b
    stream = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-threads",
                "1",
                "-select_streams",
                "v",
                "-show_entries",
                "stream=codec_name,width,height,pix_fmt,r_frame_rate,nb_frames:frame=best_effort_timestamp_time",
                "-of",
                "json",
                str(path),
            ]
        )
    )
    (video,) = stream["streams"]
    assert (video["width"], video["height"]) == (1920, 1080)
    assert (video["codec_name"], video["pix_fmt"]) == ("h264", "yuv420p")
    assert Fraction(video["r_frame_rate"]) == fps
    assert len(stream["frames"]) == int(video["nb_frames"]) == timeline["frames"]
    for i, f in enumerate(stream["frames"]):
        assert abs(float(f["best_effort_timestamp_time"]) - i / fps) < 1e-6
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-threads",
            "1",
            "-filter_threads",
            "1",
            "-i",
            str(path),
            "-f",
            "null",
            "-",
        ],
        check=True,
    )
    print(path, timeline["frames"], "frames,", fps, "fps,", end, "ms + 3 s still")


def compact(root, folder):
    """Publish the randomized pair while keeping the primary 1080p50 timeline."""
    if root.resolve() == folder.resolve():
        raise ValueError("Use a separate folder for the compact copy")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "desk_random.mp4"
    source = root / path.name
    original = json.loads(source.with_suffix(".json").read_text())
    assert sha(source) == original["sha256"]
    old = path.with_suffix(".json")
    if path.exists() and old.exists():
        current = json.loads(old.read_text())
        if current.get("original_sha256") == original["sha256"] and current[
            "sha256"
        ] == sha(path):
            verify(root, "random", folder)
            return
    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        work = Path(scratch)
        target = work / path.name
        shared = [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-xerror",
            "-y",
            "-threads",
            "1",
            "-filter_threads",
            "1",
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-an",
            "-fps_mode",
            "passthrough",
            "-c:v",
            "libx264",
            "-threads",
            "1",
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
            "-b:v",
            "1200k",
            "-passlogfile",
            str(work / "stats"),
        ]
        subprocess.run([*shared, "-pass", "1", "-f", "null", "-"], check=True)
        subprocess.run(
            [*shared, "-pass", "2", "-movflags", "+faststart", str(target)], check=True
        )
        output = original | {
            "sha256": sha(target),
            "original_sha256": original["sha256"],
            "encoding": "libx264 1200k two-pass, original timestamps and dimensions",
        }
        target.with_suffix(".json").write_text(
            json.dumps(output, indent=2, allow_nan=False) + "\n"
        )
        shutil.copyfile(source.with_suffix(".jpg"), target.with_suffix(".jpg"))
        verify(root, "random", work)
        for suffix in (".mp4", ".jpg", ".json"):
            target.with_suffix(suffix).replace(path.with_suffix(suffix))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("outputs/v5"))
    p.add_argument("--groups", nargs="+", default=["mixed", "drop"])
    p.add_argument(
        "--compact",
        type=Path,
        help="Also encode the randomized pair into this separate destination",
    )
    opt = p.parse_args()
    for group in opt.groups:
        verify(opt.root, group)
    if opt.compact:
        compact(opt.root, opt.compact)
