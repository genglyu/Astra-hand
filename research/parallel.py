"""Check selected Astra Hand modules from one project checkout.

Use --list to inspect the plan without starting any experiments.
Each run writes separate logs and trial data for the selected modules.
"""

import argparse
import concurrent.futures
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRACKS = ("elastic", "pen", "skills", "vision")
PY = ".venv/bin/python"


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def commands(track, out):
    if track == "elastic":
        return [
            ["bash", "research/elastic/run.sh", "check"],
            ["./run.sh", "glove-test", "-v"],
            [PY, "-B", "deploy/spiral_edge/glove_runtime.py", "--repeat", "1"],
        ]
    if track == "pen":
        return [
            ["bash", "research/pen/run.sh", "validate"],
            ["bash", "research/pen/run.sh", "test"],
            [PY, "-B", "deploy/hand_edge/hand_runtime.py", "--repeat", "1"],
            # Timing checks combine camera, encoder and pen records.
            [PY, "-B", "research/clock_report.py"],
            [PY, "-B", "research/camera_deadline.py"],
            [PY, "-B", "research/brake_test.py"],
            [PY, "-B", "research/brake_report.py"],
            [PY, "-B", "research/brake_report.py", "--others"],
            [PY, "-B", "research/brake_report.py", "--stress"],
            [PY, "-B", "research/brake_tail.py"],
            [PY, "-B", "research/brake_outcomes.py"],
            [PY, "-B", "research/brake_outcomes.py", "--fresh"],
        ]
    if track == "vision":
        return [
            ["bash", "research/vision/run.sh", "check"],
            ["bash", "research/vision/run.sh", "desk-check"],
        ]
    if track == "skills":
        return [["bash", "scripts/skill_run.sh", "check"]] + [
            ["bash", "scripts/skill_run.sh", k, "--out", str(out)]
            for k in ("card", "coin")
        ]
    raise ValueError(track)


def check(track, out):
    out.mkdir()
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "LP_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "MUJOCO_GL": "egl",
        "LIBGL_ALWAYS_SOFTWARE": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHON_BIN": PY,
        "PEN_GL": "mesa",
    }
    mesa = Path("/usr/share/glvnd/egl_vendor.d/50_mesa.json")
    if mesa.exists():
        env["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(mesa)
    result = {
        "path": str(ROOT),
        "head": git("rev-parse", "HEAD"),
        "branch": git("branch", "--show-current"),
        "dirty": bool(git("status", "--porcelain")),
        "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "commands": [],
    }
    start = time.monotonic()
    with (out / "check.log").open("w") as log:
        for cmd in commands(track, out):
            print("$", *cmd, file=log, flush=True)
            try:
                status = subprocess.run(
                    cmd,
                    cwd=ROOT,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                ).returncode
            except OSError as exc:
                print(exc, file=log)
                status = 127
            result["commands"].append({"args": cmd, "returncode": status})
    result["success"] = all(c["returncode"] == 0 for c in result["commands"])
    if track == "skills" and result["success"]:
        result["passed"] = {
            obj: json.loads((out / f"{obj}.json").read_text())["score"]["passed"]
            for obj in ("card", "coin")
        }
        result["success"] = all(result["passed"].values())
    result["elapsed_s"] = round(time.monotonic() - start, 2)
    result["end_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    result["head_after"] = git("rev-parse", "HEAD")
    result["branch_after"] = git("branch", "--show-current")
    result["dirty_after"] = bool(git("status", "--porcelain"))
    result["same_commit"] = (
        result["head_after"] == result["head"]
        and result["branch_after"] == result["branch"]
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--list", action="store_true", help="Show module paths and check counts only"
    )
    p.add_argument("--jobs", type=int, choices=range(1, 5), default=4)
    p.add_argument(
        "--tracks",
        nargs="+",
        choices=TRACKS,
        default=TRACKS,
        help="Check selected modules in this checkout",
    )
    p.add_argument(
        "--strict",
        action="store_true",
        help="Also fail when a source tree is dirty or changes commit or branch",
    )
    opts = p.parse_args()
    tracks = list(dict.fromkeys(opts.tracks))
    head = git("rev-parse", "HEAD")
    print("Astra Hand", head[:12], ROOT, flush=True)
    for k in tracks:
        module = Path("research") / k
        readme = ROOT / module / "README.md"
        if not readme.is_file():
            raise SystemExit(f"Missing module: {module}")
        title = readme.read_text(encoding="utf-8").splitlines()[0].removeprefix("# ")
        print(f"{module}  {title}  ({len(commands(k, module))} checks)", flush=True)
    if opts.list:
        return
    if opts.strict and git("status", "--porcelain"):
        raise SystemExit("Start a strict check from a clean checkout")
    parent = ROOT / "outputs/research"
    parent.mkdir(parents=True, exist_ok=True)
    tag = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    folder = Path(tempfile.mkdtemp(prefix=tag + "-", dir=parent))
    print(folder, flush=True)
    result = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=opts.jobs) as pool:
        tasks = {pool.submit(check, k, folder / k): k for k in tracks}
        for task in concurrent.futures.as_completed(tasks):
            key = tasks[task]
            try:
                row = task.result()
            except (OSError, subprocess.SubprocessError, ValueError, KeyError) as exc:
                row = {"success": False, "error": str(exc)}
            result[key] = row
            print(
                key,
                "ok" if row["success"] else "FAIL",
                row.get("elapsed_s", ""),
                folder / key / "check.log",
                flush=True,
            )
            (folder / "results.json").write_text(
                json.dumps(result, indent=2, sort_keys=True) + "\n"
            )
    for key, record in sorted(result.items()):
        if not record.get("same_commit", True):
            print(key, "changed branch or commit during the check")
        if record.get("dirty") or record.get("dirty_after"):
            print(key, "had local changes at start or finish")
    if opts.strict and any(
        item.get("head") != head
        or not item.get("same_commit")
        or item.get("dirty")
        or item.get("dirty_after")
        for item in result.values()
    ):
        raise SystemExit(
            "The project changed during the check or a module did not finish"
        )
    if not all(r["success"] for r in result.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
