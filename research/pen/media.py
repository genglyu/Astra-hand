"""Check physical timeline, paired provenance, frame timing and H.264 decoding."""

import argparse
import hashlib
import json
import subprocess
from fractions import Fraction
from pathlib import Path


def sha(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(root, group):
    if not __debug__:
        raise RuntimeError("Do not disable checks")
    path = root / f"desk_{group}.mp4"
    timeline = json.loads(path.with_suffix(".json").read_text())
    assert sha(path) == timeline["sha256"]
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
    audit = json.loads((root / "desk/audit.json").read_text())
    assert audit["protocol_sha256"] == sha(root / "desk/protocol.json")
    rows = [
        json.loads(line)
        for line in (root / "desk/results.jsonl").read_text().splitlines()
    ]
    scenes = []
    for s, sign in zip(sources, (-1, 1), strict=True):
        row = rows[s["id"]]
        c = row["case"]
        assert (c["group"], c["pair"], c["sign"]) == (group, 0, sign)
        assert s["archive"] == f"{group}_0_{sign:+d}.npz"
        a = next(x for x in audit["cases"] if x["id"] == s["id"])
        assert max(a["max_error"].values()) <= 1e-9
        assert s["sha256"] == a["sha256"] == sha(root / "desk" / s["archive"])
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


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("outputs/v5"))
    p.add_argument("--groups", nargs="+", default=["mixed", "drop"])
    opt = p.parse_args()
    for group in opt.groups:
        verify(opt.root, group)
