"""Evaluate one user-specified placement with both directions of hidden ballast."""

import argparse
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from desk_evidence import check_episode, checked_audit, compact, write_table
from hand_audit import audit
from hand_stats import read, records
from pass_variation import perturbations
from pen_lab import FRAC
from pen_protocol import checksum, dump
from pick_check import cases
from pick_world import OUT, X_BOUNDS, Y_BOUND


def placement(seed, x_mm, y_mm, yaw_deg, mass_g=None, com_mm=None, mu=None):
    """Leave marginal and overhanging placements in the experiment."""
    if seed < 0:
        raise ValueError("seed must be non-negative")
    pair = cases(seed, {"mixed": 1})
    x, y, a = x_mm * 0.001, y_mm * 0.001, math.radians(yaw_deg)
    m, c, f = pair[1]["z"]
    m = m if mass_g is None else mass_g
    c = c if com_mm is None else com_mm
    f = f if mu is None else mu
    if not all(math.isfinite(t) for t in (x, y, a, m, c, f)):
        raise ValueError(
            "All coordinates, material properties and angles must be finite"
        )
    if m <= 0 or f < 0 or not 0 < c <= 57 * FRAC:
        raise ValueError(
            f"Require positive mass, non-negative friction and 0 < com-mm <= {57 * FRAC:g}"
        )
    # Only reject obviously off-desk starts. Do not inspect IK or contacts.
    dx = 0.065 * abs(math.cos(a)) + 0.006
    dy = 0.065 * abs(math.sin(a)) + 0.006
    if x < X_BOUNDS[0] - dx or x > X_BOUNDS[1] + dx or abs(y) > Y_BOUND + dy:
        raise ValueError("The initial pen lies outside the tabletop")
    for row in pair:
        row.update(xy=[x, y], yaw=a, group="custom", z=[m, c * row["sign"], f])
    return pair


def main():
    if not __debug__:
        raise RuntimeError("Enable Python assertions for paired checks")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--x-mm", type=float, required=True, help="Forward from robot origin"
    )
    p.add_argument("--y-mm", type=float, required=True, help="Left of robot origin")
    p.add_argument(
        "--yaw-deg", type=float, required=True, help="Directed angle from +x toward +y"
    )
    p.add_argument("--mass-g", type=float, help="Override the sampled total mass")
    p.add_argument(
        "--com-mm", type=float, help="Positive magnitude of the two opposite offsets"
    )
    p.add_argument("--mu", type=float, help="Override the sampled friction coefficient")
    p.add_argument(
        "--seed",
        type=int,
        default=39103149,
        help="Scene seed. The transfer uses seed + 1",
    )
    p.add_argument(
        "--edge-guard",
        action="store_true",
        help="Enable the experimental near-tip draw",
    )
    p.add_argument("--root", type=Path, default=OUT)
    opt = p.parse_args()
    try:
        pair = placement(
            opt.seed, opt.x_mm, opt.y_mm, opt.yaw_deg, opt.mass_g, opt.com_mm, opt.mu
        )
    except ValueError as exc:
        p.error(str(exc))
    opt.root.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="pair.", dir=opt.root))
    print(f"本次完整记录保存在 {root}", flush=True)
    source = root / "cases.json"
    dump(source, pair)
    study = root / "desk"
    command = [
        sys.executable,
        Path(__file__).with_name("desk_trial.py"),
        "--jobs",
        "1",
        "--cases",
        source,
        "--seed",
        str(opt.seed),
        "--isolated-planner",
        "--grip-seed",
        str(opt.seed + 1),
        "--samples",
        "--record",
        "1",
        "--stop",
        "--out",
        study,
    ]
    if opt.edge_guard:
        command.append("--edge-guard")
    subprocess.run(command, check=True)
    audit(study)
    report(root, opt, pair)


def report(root, opt, pair):
    study = root / "desk"
    source = root / "cases.json"
    cfg = read(study / "protocol.json")
    assert cfg["cases"] == pair and cfg["case_file"] == checksum(source)
    assert cfg.get("edge_guard", False) == opt.edge_guard
    offsets = perturbations(opt.seed + 1, pair)
    assert cfg["grip_delta_mm_deg"] == offsets
    rows = records(study)
    verified = checked_audit(study, rows)
    assert verified["raw_archives_checked"] == 2
    for row in rows:
        check_episode(row, cfg)
    results = [compact("custom", r, offsets) for r in rows]
    write_table(root / "episodes.csv", results)
    dump(
        root / "summary.json",
        {
            "requested_egl_vendor": os.getenv("__EGL_VENDOR_LIBRARY_FILENAMES"),
            "protocol": cfg,
            "verified": verified,
            "csv_sha256": checksum(root / "episodes.csv"),
        },
    )
    for r in results:
        print(
            f"重心 {r['com_mm']:+.2f} mm，拨回 {r['nudges']} 次，自主放回 {r['placements']} 次，"
            f"转笔 {r['spin_attempts']} 次，局部通过 {r['turn_pass'] or '未开转'}，"
            f"整场通过 {r['success']}，传感许可 {r['sensor_votes'] or '未开转'}，传感确认且通过 {r['confirmed']}"
        )
        if r["violations"]:
            print(
                f"  首次越界 {r['first_violation_ms']} ms，阶段 {r['first_violation_stage']}，全场涉及 {r['violations']}"
            )
        if not r["spin_attempts"]:
            print(f"  未进入转笔，结局 {r['outcome']}")
    print(
        f"两条电机流从初态重放，最大差 {verified['max_abs_error']:.3g}。详见 {root / 'episodes.csv'}"
    )


if __name__ == "__main__":
    main()
