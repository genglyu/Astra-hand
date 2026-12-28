"""Replay a primary validation set with an extra RGB traction check and safe withdrawal."""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from skill_drive import Eyes
from skill_entry import run, save
from skill_plan import Plan
from skill_trials import check
from skill_world import OUT, Sample, desk

STOPS = ("lost_traction", "no_slide_evidence")


def inspect(key, report, tape):
    score = report["score"]
    policy = report["policy"]
    times = report["times_ms"]
    out = {
        "id": key,
        "passed": score["passed"],
        "failures": score["failures"],
        "outcome": policy["outcome"],
        "probe": policy.get("probe"),
        "ms": times["end"],
        "speed_ratio": score["speed_ratio"],
        "peak_digit_n": score["peak_digit_n"],
        "unexpected_overlap_mm": score["overlap_mm"][3],
        "state_sha256": score["state_sha256"],
        "control_sha256": score["control_sha256"],
        "reference_sha256": report["reference_sha256"],
        "camera_sha256": score["camera_sha256"],
    }
    if policy["outcome"] in STOPS:
        n = round(0.001 / tape["dt"])
        q = tape["qpos"]
        forces = tape["force"][-250 * n :]
        tip = Plan().contact_xy
        # Audit at 1 kHz until the beginning of the vertical withdrawal.
        pad = np.array(
            [
                tip(v)
                for v in q[times["probe"] * n : (times["withdraw"] + 220) * n : n, :58]
            ]
        )
        centers = desk(q[:, 58:61])
        drift = np.max(np.linalg.norm(centers[-250 * n :] - centers[-1], axis=1))
        clear = (
            not np.any(forces[:, 1:]) and forces[:, 0].mean() > 0.005 and drift < 0.5
        )
        out["stop"] = {
            "brake_ms": times["brake"] - times["probe"],
            "max_tip_from_start_mm": float(
                np.max(np.linalg.norm(pad - policy["start_mm"], axis=1))
            ),
            "end_motion_mm": float(np.linalg.norm(centers[-1] - centers[0])),
            "settling_mm": float(drift),
            "table_mean_n": float(forces[:, 0].mean()),
            "hand_peak_n": float(forces[:, 1:].max()),
            "clean_return": bool(clear and score["failures"] == [policy["outcome"]]),
        }
    return out


def batch(job):
    src, dest = job
    eyes = Eyes()
    results = []
    try:
        for before in src:
            key = before["id"]
            report, tape = run(Sample(**before["sample"]), eyes, mode="guard")
            row = inspect(key, report, tape)
            keep = not row["passed"] or key.endswith("_00")
            save(dest / key, report, tape if keep else None)
            del tape
            print(
                key,
                row["outcome"],
                row["failures"],
                row["state_sha256"] == before["score"]["state_sha256"],
                flush=True,
            )
            results.append(row)
    finally:
        eyes.close()
    return results


def compare(baseline, results):
    old = {r["id"]: r["score"] for r in baseline}
    assert len(old) == len(results) and set(old) == {r["id"] for r in results}

    def group(rows):
        reverted = [r for r in rows if "stop" in r]
        return {
            "n": len(rows),
            "passed_before": sum(old[r["id"]]["passed"] for r in rows),
            "passed_after": sum(r["passed"] for r in rows),
            "unexpected_before": sum(
                "unexpected_contact" in old[r["id"]]["failures"] for r in rows
            ),
            "unexpected_after": sum(
                "unexpected_contact" in r["failures"] for r in rows
            ),
            "stopped": len(reverted),
            "clean_return": sum(r["stop"]["clean_return"] for r in reverted),
            "same_control_and_state": sum(
                all(r[k] == old[r["id"]][k] for k in ["state_sha256", "control_sha256"])
                for r in rows
            ),
            "lost_success": [
                r["id"] for r in rows if old[r["id"]]["passed"] and not r["passed"]
            ],
            "speed_ratio_max": max(r["speed_ratio"] for r in rows),
            "max_tip_from_start_mm": max(
                (r["stop"]["max_tip_from_start_mm"] for r in reverted), default=None
            ),
            "max_end_motion_mm": max(
                (r["stop"]["end_motion_mm"] for r in reverted), default=None
            ),
        }

    return {
        prefix: group([r for r in results if r["id"].startswith(prefix)])
        for prefix in sorted({r["id"].rsplit("_", 1)[0] for r in results})
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, default=OUT / "validation/summary")
    p.add_argument("--out", type=Path, default=OUT / "guard")
    p.add_argument("--report", type=Path)
    p.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=3)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    check(args.reference)
    digest = json.loads((args.reference / "metrics.json").read_text())["rows_sha256"]
    src = [
        json.loads(t)
        for t in (args.reference / "trials.jsonl").read_text().splitlines()
    ]
    rows = [r for r in src if r["mode"] == "predict"]
    path = args.report or args.out / "guard.json"
    if not args.check:
        # Keep paired card/coin workloads together. Test adverse conditions first.
        rows.sort(
            key=lambda r: ("slippery" not in r["id"], r["id"].split("_")[-1], r["id"])
        )
        tasks = [
            ([r for k, r in enumerate(rows) if k // 2 % args.jobs == i], args.out)
            for i in range(args.jobs)
        ]
        with ProcessPoolExecutor(
            max_workers=args.jobs, mp_context=mp.get_context("spawn")
        ) as pool:
            results = sorted(
                (r for group in pool.map(batch, tasks) for r in group),
                key=lambda r: r["id"],
            )
        data = {
            "paired_to": digest,
            "summary": compare(rows, results),
            "results": results,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    record = json.loads(path.read_text())
    assert record["paired_to"] == digest
    assert record["summary"] == compare(rows, record["results"])
    print(json.dumps(record["summary"], indent=2))


if __name__ == "__main__":
    main()
