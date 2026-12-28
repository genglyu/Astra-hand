"""Fresh dual-Wave trials from a randomly placed coin to the donor's old start."""

import argparse
import hashlib
import json
import multiprocessing as mp
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from zipfile import BadZipFile

import mujoco
import numpy as np
import scipy
from skill_coins import SUITES, conditions
from skill_entry import save
from skill_exchange import continuation, run
from skill_return import BothEyes
from skill_world import OUT

SEED = 5270281
FOLLOW_SEED = 91532704
COUNT = 16


def compact(key, record):
    log = record["policy"]
    score = record["score"]
    second = score.get("return", score)
    first = second.get("handoff", second)
    extra = {}
    if "demo" in log:
        extra["third"] = {
            "mode": continuation(log),
            "start_passed": "return" in score and second["passed"],
            "released": "demo_open" in record["times_ms"],
            "waited": "demo_settle" in record["times_ms"],
            "last_gap_mm": [r["gap_mm"] for r in log["demo"][-2:]],
        }
    if log.get("orient"):
        extra["tilt"] = log.get("tilt")
    if log.get("balance"):
        extra["balance"] = True
    if log.get("fusion"):
        extra["joint_stages"] = sorted(
            {row["stage"] for row in log["return"] if "original" in row}
        )
    if log.get("refine"):
        extra["refit_frames"] = sum(
            observation.get("restart", False)
            for row in log["return"]
            for observation in row["reading"].values()
        )
    return {
        **extra,
        "id": key,
        "sample": record["sample"],
        "outcome": log["outcome"],
        "times_ms": record["times_ms"],
        "reference_sha256": record["reference_sha256"],
        "offset_mm": log.get("return_shift_mm"),
        "residual_mm": log.get("return_residual_mm"),
        "gap_mm": [row["gap_mm"] for row in log["return"] if row["stage"] == "ret_rim"],
        "pickup_passed": first["pickup"]["passed"],
        "handoff_passed": first["passed"],
        "right_released": "open" in record["times_ms"],
        "left_released": "ret_open" in record["times_ms"],
        "score": score,
    }


def worker(task):
    selected, out, resume, refine, fusion, balance, follow, orient = task
    eyes = BothEyes()
    try:
        for key, sample in selected:
            stem = out / key
            log = stem.with_suffix(".json")
            if resume and log.exists():
                saved = json.loads(log.read_text())
                assert saved["sample"] == asdict(sample) and saved["policy"]["correct"]
                assert saved["policy"].get("refine", False) == refine
                assert saved["policy"].get("fusion", False) == fusion
                assert saved["policy"].get("balance", False) == balance
                assert saved["policy"].get("orient", False) == orient
                assert (
                    "return" in saved["policy"]
                    and continuation(saved["policy"]) == follow
                    and "standoff_mm" not in saved["policy"]
                )
                if (
                    saved["score"]["passed"]
                    and not key.endswith("_00")
                    and saved["policy"].get("tilt", {}).get("applied_deg", 0) == 0
                ):
                    continue
                if stem.with_suffix(".npz").exists():
                    try:
                        with np.load(stem.with_suffix(".npz")) as src:
                            assert len(src["qpos"]) == saved["score"]["steps"] + 1
                    except (BadZipFile, EOFError, ValueError):
                        print(
                            key,
                            "incomplete tape, rerunning from the same initial condition",
                            flush=True,
                        )
                    else:
                        continue
            record, tape = run(
                sample,
                eyes,
                cycle=True,
                refine=refine,
                fusion=fusion,
                balance=balance,
                orient=orient,
                resume=follow,
            )
            score = record["score"]
            # Retain every failure, each preselected first case and all actual
            # orientation changes for later contact and decision replay.
            keep = (
                key.endswith("_00")
                or not score["passed"]
                or record["policy"].get("tilt", {}).get("applied_deg", 0) != 0
            )
            save(stem, record, tape if keep else None)
            del tape
            print(
                key,
                score["passed"],
                score["failures"],
                record["times_ms"]["end"],
                flush=True,
            )
    finally:
        eyes.close()


def summary(rows, seed, count):
    assert len(rows) == len(SUITES) * count
    assert len({r["id"] for r in rows}) == len(rows)
    for row, (key, sample) in zip(rows, conditions(seed, count), strict=True):
        assert row["id"] == key and row["sample"] == asdict(sample)
        score = row["score"]
        second = score.get("return", score)
        first = second.get("handoff", second)
        t = row["times_ms"]
        if "tilt" in row:
            assert (row["tilt"] is not None) == ("ret_aim" in t)
            if row["tilt"] is not None:
                from wrist_profile import CHAMFER, DIAMETER

                tilt = row["tilt"]
                radius = DIAMETER / 2
                obs = tilt["observed_deg"]
                assert len(obs) == 2 and abs(obs[1] - obs[0]) < 2
                cross = radius * np.sin(np.deg2rad(np.mean(obs)))
                assert abs(cross - tilt["rim_error_mm"]) < 1e-10
                bound = np.rad2deg(np.arcsin(1.5 / radius))
                expected = (
                    0.0
                    if abs(cross) <= CHAMFER
                    else np.clip(np.mean(obs), -bound, bound)
                )
                assert abs(expected - tilt["applied_deg"]) < 1e-10
                assert 0 <= tilt["estimated_speed_ratio"] < 0.95
        if "third" in row:
            third = row["third"]
            assert third["start_passed"] == ("return" in score and second["passed"])
            assert third["released"] == ("demo_open" in t)
            assert third["waited"] == ("demo_settle" in t)
            assert ("demo_align" in t) == ("return" in score)
            if "return" in score:
                assert t["demo_align"] == t["ready"] + 200
                assert second["steps"] * sample.step_us == t["demo_align"] * 1000
                assert second["passed"] == (not second["failures"])
                assert score["duration_ms"] == t["end"] - t["ready"]
                assert score["extra_hold_ms"] == 150 * third["waited"]
                assert score["extra_fit_ms"] == 520 * ("demo_fit" in t)
                assert score["within_old_0.08_mm"] == (score["demo_overlap_mm"] < 0.08)
                assert all(
                    "prior_" + reason in score["failures"]
                    for reason in second["failures"]
                )
                if third["released"]:
                    assert "demo_rim" in t and t["demo_open"] > t["demo_rim"]
            if score["passed"]:
                assert third["start_passed"] and third["released"] and "demo_show" in t
                assert score["unsupported_steps"] == 0 and score["shared_ms"] > 100
                assert score["left_min_n"] > 0.05 and score["right_max_n"] == 0
                assert (
                    score["translation_mm"] > 80
                    and score["error_mm"] < 1.5
                    and score["settling_mm"] < 0.2
                )
                assert (
                    score["duration_ms"]
                    == 4600 + score["extra_hold_ms"] + score["extra_fit_ms"]
                )
                assert score["donor_min_n"] > 0.05 and score["peak_receiver_n"] <= 2.75
        assert score["passed"] == (not score["failures"])
        assert score["steps"] * sample.step_us == t["end"] * 1000
        assert (
            row["handoff_passed"] == first["passed"]
            and row["pickup_passed"] == first["pickup"]["passed"]
        )
        assert row["right_released"] == ("open" in t) and row["left_released"] == (
            "ret_open" in t
        )
        if score["passed"]:
            for phase in (first, second, score):
                assert (
                    phase["speed_ratio"] <= 1
                    and phase["soft_errors"] == phase["clips"] == 0
                )
                assert (
                    phase["peak_digit_n"] <= 2.75
                    and max(phase["overlap_mm"][1:]) <= 0.16
                )
                assert (
                    phase["overlap_mm"][0] <= 0.13 and phase["unsupported_steps"] == 0
                )
            stages = [(first, "open"), (second, "ret_open")]
            if "third" in row:
                stages.append((score, "demo_open"))
            for phase, key in stages:
                a, b = phase["shared_window_ms"]
                assert a < t[key] < b and b - a == phase["shared_ms"]
            assert (
                "handoff" in second
                and first["passed"]
                and first["pickup"]["passed"]
                and row["outcome"] == "confirmed"
            )
            assert t.get("demo_align", t["end"]) == t["ready"] + 200
            assert (
                second["unsupported_steps"] == 0
                and second["shared_ms"] >= 100
                and first["shared_ms"] >= 100
            )
            assert second["right_min_n"] > 0.03 and second["left_max_n"] == 0
            assert (
                second["error_mm"] <= 2.5
                and second["normal_deg"] <= 8
                and second["settling_mm"] <= 0.35
            )
            assert (
                second["body_error_rad"] <= 0.002
                and second["hand_command_error_rad"] <= 1e-13
            )
    results = {}
    for suite in SUITES:
        group = [r for r in rows if r["id"].startswith(suite + "_")]
        passed = [r for r in group if r["score"]["passed"]]
        values = {
            k: sum(r[k] for r in group)
            for k in (
                "pickup_passed",
                "handoff_passed",
                "right_released",
                "left_released",
            )
        }
        values.update(
            n=len(group),
            passed=len(passed),
            ready=sum("ready" in r["times_ms"] for r in group),
            confirmed=sum(r["outcome"] == "confirmed" for r in group),
            failures=dict(Counter(k for r in group for k in r["score"]["failures"])),
        )
        fields = ["error_mm", "shared_ms", "peak_digit_n"]
        if "third" in rows[0]:
            values.update(
                start_passed=sum(r["third"]["start_passed"] for r in group),
                attempted=sum("demo_align" in r["times_ms"] for r in group),
                touched=sum(
                    "return" in r["score"] and r["score"]["shared_ms"] > 0
                    for r in group
                ),
                unsupported_steps=sum(
                    r["score"].get("unsupported_steps", 0) for r in group
                ),
                unplanned_contacts=sum(
                    any("unexpected_contact" in s for s in r["score"]["failures"])
                    for r in group
                ),
                last_released=sum(r["third"]["released"] for r in group),
                waited=sum(r["third"]["waited"] for r in group),
                passed_below_008=sum(r["score"]["within_old_0.08_mm"] for r in passed),
            )
            fields.extend(
                ["left_min_n", "translation_mm", "demo_overlap_mm", "settling_mm"]
            )
        else:
            fields.extend(["normal_deg", "right_min_n", "body_error_rad"])
        if passed:
            for field in fields:
                x = [r["score"][field] for r in passed]
                values[field] = {
                    "min": min(x),
                    "median": float(np.median(x)),
                    "max": max(x),
                }
        results[suite] = values
    return results


def compare(raw, refined):
    result = {"changed": [], "new_pass": [], "lost_pass": [], "same": 0}
    for base, new in zip(raw, refined, strict=True):
        assert base["sample"] == new["sample"] and base["id"] == new["id"]
        a, b = base["score"], new["score"]
        assert a.get("handoff", a) == b.get("handoff", b)
        if a == b:
            result["same"] += 1
        else:
            if ("tilt" in base) != ("tilt" in new):
                assert (new.get("tilt") or {}).get("applied_deg", 0) or new[
                    "outcome"
                ] in ("ret_tilt_drift", "ret_tilt_speed")
            elif base.get("balance") == new.get("balance"):
                assert not a["passed"] and (
                    new.get("refit_frames", 0) > 0 or new.get("joint_stages")
                )
            result["changed"].append(new["id"])
        if a["passed"] != b["passed"]:
            result["new_pass" if b["passed"] else "lost_pass"].append(new["id"])
    return result


def title(refine, fusion, balance, follow, orient=False):
    return (
        ("cycles_" + follow if follow else "cycles")
        + ("_refined" if refine else "")
        + ("_fusion" if fusion else "")
        + ("_balanced" if balance else "")
        + ("_oriented" if orient else "")
    )


def check(dest, refine=False, fusion=False, balance=False, follow=None, orient=False):
    name = title(refine, fusion, balance, follow, orient)
    meta = json.loads((dest / (name + ".json")).read_text())
    text = (dest / (name + ".jsonl")).read_text()
    assert hashlib.sha256(text.encode()).hexdigest() == meta["rows_sha256"]
    rows = [json.loads(line) for line in text.splitlines()]
    assert meta["summary"] == summary(rows, meta["seed"], meta["count"])
    assert all(
        ("refit_frames" in r) == refine
        and ("joint_stages" in r) == fusion
        and ("balance" in r) == balance
        and ("tilt" in r) == orient
        and r.get("third", {}).get("mode") == follow
        for r in rows
    )
    for k, s in meta["summary"].items():
        print(k, s["pickup_passed"], s["handoff_passed"], s["passed"], "/", s["n"])
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument(
        "--orient",
        action="store_true",
        help="match the right pinch diameter to the observed plane",
    )
    p.add_argument(
        "--balance",
        action="store_true",
        help="use the static preload for the left donor",
    )
    p.add_argument(
        "--fusion",
        action="store_true",
        help="fit both outlines jointly at an uncertain return check",
    )
    p.add_argument(
        "--refine",
        action="store_true",
        help="repeat the same conditions with the alternate contour detector",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="continue an interrupted run using identical trial conditions",
    )
    p.add_argument(
        "--continue",
        dest="follow",
        choices=("hold", "brake"),
        help="evaluate all three transfers on fresh conditions",
    )
    p.add_argument("--seed", type=int)
    p.add_argument("--count", type=int, default=COUNT)
    p.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=3)
    p.add_argument("--out", type=Path)
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    if args.seed is None:
        args.seed = FOLLOW_SEED if args.follow else SEED
    name = title(args.refine, args.fusion, args.balance, args.follow, args.orient)
    if not args.out:
        args.out = OUT / name
    dest = args.report or args.out / "summary"
    if not args.check:
        if args.count <= 0 or args.seed < 0:
            p.error("positive count and nonnegative seed required")
        cases = list(conditions(args.seed, args.count))
        ordered = sorted(cases, key=lambda z: z[0].rsplit("_", 1)[1])
        tasks = [
            (
                ordered[j :: args.jobs],
                args.out,
                args.resume,
                args.refine,
                args.fusion,
                args.balance,
                args.follow,
                args.orient,
            )
            for j in range(args.jobs)
        ]
        with ProcessPoolExecutor(
            max_workers=args.jobs, mp_context=mp.get_context("spawn")
        ) as pool:
            list(pool.map(worker, tasks))
        rows = [
            compact(key, json.loads((args.out / f"{key}.json").read_text()))
            for key, sample in cases
        ]
        text = "".join(
            json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n"
            for row in rows
        )
        result = {
            "seed": args.seed,
            "count": args.count,
            "mujoco": mujoco.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "rows_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "summary": summary(rows, args.seed, args.count),
        }
        dest.mkdir(exist_ok=True, parents=True)
        (dest / (name + ".jsonl")).write_text(text)
        (dest / (name + ".json")).write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
    check(dest, args.refine, args.fusion, args.balance, args.follow, args.orient)


if __name__ == "__main__":
    main()
