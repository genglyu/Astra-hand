"""Archive the reproducible project and recorded results, leaving out vendor assets."""

import argparse
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = (
    "README.md",
    "SENSORS.md",
    "IN_HAND.md",
    "VISION.md",
    "EFFORT.md",
    "SPIN.md",
    "TRICKS.md",
    "T800.md",
    "DUAL.md",
    "CHOPSTICKS.md",
    "MAGIC.md",
    "WRIST.md",
    "FRICTION.md",
    "REVIEW.md",
)
MAGIC_DOCS = ("MAGIC.md", "DUAL.md", "WRIST.md", "FRICTION.md", "REVIEW.md")
PATTERNS = (
    "scripts/*.py",
    "scripts/*.sh",
    "models/*.npz",
    "controls/*",
    "deploy/*",
    "outputs/*.npz",
    "outputs/*.mp4",
    "outputs/*.usdc",
    "outputs/*.csv",
    "outputs/*.json",
    "outputs/*.png",
    "outputs/edge/**/*",
    "outputs/isaac/*",
    "outputs/v3/**/*",
)


def package(chopsticks=False, magic=False, dual=False):
    docs, patterns, filename = DOCS, PATTERNS, "Astra-hand.zip"
    if dual:
        docs, filename = ("DUAL.md",), "T800-Dual.zip"
        patterns = (
            *PATTERNS[:5],
            "outputs/v3/magic/dual*",
            "outputs/v3/magic/pass*",
            "outputs/v3/magic/roundtrip*",
            "outputs/v3/magic/return_wrist.png",
            "outputs/v3/magic/return_study.json",
            "outputs/v3/magic/wrist_clearance.json",
            "outputs/v3/t800/paired/*",
            "outputs/v3/spin/feedback.npz",
            "outputs/v3/economy/ball.npz",
            "outputs/v3/economy/apple.npz",
            "outputs/v3/tricks/walk.npz",
            "outputs/v3/tricks/toss.npz",
        )
    elif chopsticks:
        docs, filename = ("CHOPSTICKS.md",), "Chopsticks.zip"
        patterns = (*PATTERNS[:5], "outputs/v3/standard/*")
    elif magic:
        docs, filename = MAGIC_DOCS, "Magic.zip"
        patterns = (*PATTERNS[:5], "outputs/v3/magic/**/*")
    files = set(
        map(
            Path,
            (
                *docs,
                "run.sh",
                "requirements.txt",
                "requirements-train.txt",
                ".gitignore",
            ),
        )
    )
    for pattern in patterns:
        for item in ROOT.glob(pattern):
            if (
                item.is_file()
                and not item.is_symlink()
                and not item.name.startswith(".")
                and ".part." not in item.name
            ):
                files.add(item.relative_to(ROOT))
    for name in docs:
        for href in re.findall(r"\]\(([^)]+)\)", (ROOT / name).read_text()):
            if (
                not href.startswith("https://")
                and Path(href.split("#")[0]) not in files
            ):
                raise FileNotFoundError(
                    f"{name} refers to a file missing from the archive: {href}"
                )
    target = ROOT / "outputs" / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(".part.zip")
    with zipfile.ZipFile(
        temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as out:
        if docs[0] != "README.md":
            out.write(ROOT / docs[0], "Astra-hand/README.md")
        for name in sorted(files):
            out.write(ROOT / name, "Astra-hand/" + name.as_posix())
    with zipfile.ZipFile(temp) as package:
        if package.testzip() is not None:
            raise ValueError("Archive failed integrity check")
    temp.replace(target)
    print(target, len(files), "files", target.stat().st_size, "bytes")


if __name__ == "__main__":
    options = argparse.ArgumentParser()
    group = options.add_mutually_exclusive_group()
    group.add_argument(
        "--chopsticks",
        action="store_true",
        help="Package the chopsticks example and its evidence only",
    )
    group.add_argument(
        "--magic",
        action="store_true",
        help="Package only the close-up magic, optics, and card friction experiments",
    )
    group.add_argument(
        "--dual",
        action="store_true",
        help="Package the two-Wave robot, demonstrations and control tests",
    )
    package(**vars(options.parse_args()))
