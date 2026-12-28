"""Join unmodified H.264 takes, retain the speed labels, and add chapter navigation."""

import json
import subprocess
import tempfile
from pathlib import Path

from tricks import OUT

CLIPS = (
    ("Snap Change", OUT.parent / "poker" / "poker.mp4"),
    ("指背滚币", OUT / "walk.mp4"),
    ("抛币与接回", OUT / "toss.mp4"),
    ("圆头道具旋转抛接", OUT / "prop.mp4"),
)


def probe(path):
    cmd = [
        "ffprobe",
        "-loglevel",
        "error",
        "-select_streams",
        "v:0",
        "-show_chapters",
        "-show_streams",
        "-of",
        "json",
        str(path),
    ]
    result = json.loads(subprocess.check_output(cmd))
    (v,) = result["streams"]
    assert (
        v["codec_name"],
        v["width"],
        v["height"],
        v["pix_fmt"],
        v["avg_frame_rate"],
    ) == ("h264", 1600, 900, "yuv420p", "50/1")
    return int(v["nb_frames"]), len(result.get("chapters", []))


def main():
    start = 0
    meta = [";FFMETADATA1", "title=Sharpa Wave 01 · 单手花式动作"]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        names = []
        for i, (label, src) in enumerate(CLIPS):
            name = f"take{i}.mp4"
            (path / name).symlink_to(src.resolve())
            names.append(f"file {name}")
            frames, _ = probe(src)
            end = start + frames
            meta.extend(
                (
                    "[CHAPTER]",
                    "TIMEBASE=1/50",
                    f"START={start}",
                    f"END={end}",
                    f"title={label}",
                )
            )
            start = end
        (path / "input.txt").write_text("\n".join(names) + "\n")
        (path / "chapters.txt").write_text("\n".join(meta) + "\n")
        dest = OUT / "show.part.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-xerror",
                "-y",
                "-f",
                "concat",
                "-i",
                "input.txt",
                "-f",
                "ffmetadata",
                "-i",
                "chapters.txt",
                "-map",
                "0:v:0",
                "-map_metadata",
                "1",
                "-map_chapters",
                "1",
                "-c:v",
                "copy",
                "-movflags",
                "+faststart",
                str(dest),
            ],
            cwd=path,
            check=True,
        )
        assert probe(dest) == (start, len(CLIPS))
        subprocess.run(
            ["ffmpeg", "-v", "error", "-xerror", "-i", str(dest), "-f", "null", "-"],
            check=True,
        )
        movie = dest.with_name("show.mp4")
        dest.replace(movie)
        print(movie, start / 50, "seconds")


if __name__ == "__main__":
    main()
