"""Keep the original collision-checked spline when returning from a power cut."""

import argparse
import json
from functools import partial
from multiprocessing import get_context

import numpy as np
from glove_cross import digest
from glove_cycles import block
from glove_mixed_load import DEST, SEED, release_timing, run
from glove_model import write_json

OUT = DEST / "paired"
GROUPS = {"reviewed": (72, SEED), "fresh": (36, 19854735)}


def one(job, *, edge=False):
    group, i, c, mode = job
    poses = []

    def inspect(case, x, r):
        poses.append(r["ref"][r["stop"] :].copy())
        if not case.end_stops or case.stop_settle != "local" or not case.off:
            raise ValueError("Restricted to backed stops and local settling")
        return release_timing(case, x, r)

    first_key, old = run((i, c, mode), diagnose=inspect)
    variant = "buffer" if edge else "planned"
    _, new = run(
        (i, c, mode), diagnose=inspect, restore_plan="buffer" if edge else "unmodified"
    )
    if group == "reviewed":
        source = json.loads((DEST / (first_key + ".json")).read_text())
        if any(old[k] != v for k, v in source.items()):
            raise ValueError(f"Old result changed: {first_key}")
    for key in (
        "test",
        "posture_sha256",
        "drive_sha256",
        "reference_sha256",
        "unit_sha256",
        "controller_sha256",
        "noise_sha256",
        "retained",
        "aligned",
        "drift_mm",
        "rotation_deg",
        "initial_sha256",
    ):
        if old[key] != new[key]:
            raise ValueError(f"Mismatch before opening {key} at {first_key}")
    angle = abs(np.rad2deg(poses[1] - poses[0])).max(0)
    rows = []
    for name, v, ref in zip(("advance", variant), (old, new), poses, strict=True):
        if v["hold_Nm2s"] != 0 or v["off_peak_Nm"] != 0:
            raise ValueError("Unexpected drive while disabled")
        rows.append(
            {
                "group": group,
                "rule": name,
                "seed": c.seed,
                "index": i,
                "mode": mode,
                "unit": v["unit"],
                "ref_sha256": digest(ref),
                **{f"change_{j:02}_deg": float(q) for j, q in enumerate(angle)},
                **{
                    k: v[k]
                    for k in (
                        "initial_sha256",
                        "noise_sha256",
                        "unit_sha256",
                        "controller_sha256",
                        "posture_sha256",
                        "drive_sha256",
                        "command_sha256",
                        "release_drive_sha256",
                        "opened",
                        "released",
                        "aligned",
                        "retained",
                        "drift_mm",
                        "rotation_deg",
                        "hold_Nm2s",
                        "travel_excess_deg",
                        "saturated",
                        "firmware_violations",
                        "peak_speed_ratio",
                        "peak_effort_ratio",
                        "reopen_Nm2s",
                        "cycle_Nm2s",
                        "active_work_J",
                        "clear_ms",
                        "normal_release_N",
                        "release_inter_Ns",
                        "release_inter_peak_N",
                        "reopen_max_abs_deg",
                        "reopen_max_pp_deg",
                        "last_over_0_10_ms",
                        "opening_rms_deg",
                        "entry_error_deg",
                        "late_motion_rms_deg",
                        "peak_amp_deg",
                        "actuator_replay_error_Nm",
                        "off_peak_Nm",
                        "release_excess_deg",
                        "external",
                    )
                },
                **v["inter_timing"],
            }
        )
    return group + "_" + first_key, rows


def main(jobs, edge):
    directory = DEST / "edge" if edge else OUT
    tasks = [
        (name, i, c, mode)
        for name, (n, seed) in GROUPS.items()
        for i, c in block("cylinder", n, seed)
        for mode in ("sudden", "fade")
    ]
    pairs = {}
    with get_context("spawn").Pool(jobs) as pool:
        for key, rows in pool.imap_unordered(partial(one, edge=edge), tasks):
            pairs[key] = rows
            write_json(directory / (key + ".json"), rows)
            print(
                len(pairs),
                key,
                *[round(v["stroke_peak_N"], 6) for v in rows],
                *[
                    round(rows[1][k], 6)
                    for k in (
                        "travel_excess_deg",
                        "reopen_max_abs_deg",
                        "clear_ms",
                        "reopen_Nm2s",
                    )
                ],
                flush=True,
            )
    assert len(pairs) == 216
    write_json(
        directory / "metrics.json", [r for key in sorted(pairs) for r in pairs[key]]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--edge", action="store_true")
    args = p.parse_args()
    main(args.jobs, args.edge)
