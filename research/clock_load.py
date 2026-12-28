"""One-shot repetitions of a fixed, clocked pen sensor replay under ambient host load.

Compares two increments from the invoking nice value. Never requests higher
priority, changes other tasks, or feeds simulated observations back into motion.
"""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPLAY = ROOT / "research/pen/relief_clock.py"
ORDER = (5, 20, 20, 5, 5, 20)


def cpu_totals():
    """Record USER_HZ totals. Idle and iowait both count as non-computing."""
    rows = {}
    for row in Path("/proc/stat").read_text().splitlines():
        if row.startswith("cpu"):
            name, *v = row.split()
            rows[name] = list(map(int, v[:8]))
    return rows


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(o):
    source = o.source.resolve()
    if not (source / "manifest.json").is_file():
        raise FileNotFoundError(f"Missing response replay manifest in {source}")
    folder = ROOT / "outputs/research"
    folder.mkdir(exist_ok=True, parents=True)
    out = Path(tempfile.mkdtemp(prefix="clock-" + o.block + "-", dir=folder))
    print(out, flush=True)
    order = ORDER if o.block == "concurrent" else ORDER[::-1]
    base = os.getpriority(os.PRIO_PROCESS, 0)
    env = {
        **os.environ,
        **{
            k: "1"
            for k in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            )
        },
    }
    start = {
        "block": o.block,
        "increments": order,
        "initial_nice": base,
        "cpus": o.cpus,
        "cores": os.cpu_count(),
        "manifest": digest(source / "manifest.json"),
        "replay": digest(REPLAY),
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
    }
    (out / "run.json").write_text(json.dumps(start, indent=2) + "\n")
    for i, increment in enumerate(order):
        sub = out / str(i)
        sub.mkdir()
        cmd = [
            "taskset",
            "--cpu-list",
            ",".join(map(str, o.cpus)),
            "nice",
            "-n",
            str(increment),
            ".venv/bin/python",
            "-B",
            str(REPLAY),
            str(source),
            "--out",
            str(sub),
        ]
        before = cpu_totals()
        with (sub / "log.txt").open("w") as log:
            subprocess.run(
                cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True
            )
        context = {"before": before, "after": cpu_totals()}
        (sub / "cpu.json").write_text(json.dumps(context, indent=2) + "\n")
        rec = json.loads((sub / "clock.json").read_text())
        if (
            rec["nice"] != min(19, base + increment)
            or rec["cpus"] != o.cpus
            or rec["manifest_sha256"] != start["manifest"]
            or digest(REPLAY) != start["replay"]
        ):
            raise ValueError("Scheduling or replay settings changed")
        print(
            i,
            rec["nice"],
            rec["start"],
            rec["serial"]["all_missed"],
            rec["parallel"]["all_missed"],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("block", choices=("concurrent", "lighter"))
    p.add_argument(
        "--source", type=Path, default=ROOT / "outputs/v5/response/relieve_device"
    )
    p.add_argument("--cpus", type=int, nargs=2, default=[2, 4])
    args = p.parse_args()
    if args.cpus != sorted(set(args.cpus)) or not set(
        args.cpus
    ) <= os.sched_getaffinity(0):
        p.error("Select two available CPU IDs, in ascending order")
    run(args)
