"""Repeat two complete transfers or the tilt comparison at other integration intervals."""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

from skill_coins import conditions
from skill_cycles import SEED, compact
from skill_entry import save
from skill_exchange import run, verify
from skill_return import BothEyes
from skill_world import OUT, Sample

INTERVALS = (250.0, 125.0, 62.5)


def cases(alignment=False):
    if alignment:
        low = dict(conditions(SEED, 1))["slippery_coin_00"]
        return {"center_first": (low, "center"), "orient_first": (low, "orient")}
    first = next(conditions(SEED, 1))[1]
    return {
        "continuation_random": (first, "hold"),
        "continuation_brake": (Sample(kind="coin"), "brake"),
    }


def experiment(task):
    name, sample, mode, folder = task
    eyes = BothEyes()
    try:
        if mode in ("center", "orient"):
            record, tape = run(
                sample, eyes, cycle=True, fusion=True, orient=mode == "orient"
            )
        else:
            record, tape = run(sample, eyes, resume=mode)
        stem = folder / (name + f"_{sample.step_us:g}".replace(".", "p") + "us")
        save(stem, record, tape)
        verify(record, tape)
        print(stem, record["score"]["passed"], record["score"]["failures"], flush=True)
        return compact(name, record)
    finally:
        eyes.close()


def original(root, name):
    if name == "center_first":
        rows = (root / "cycles_fusion.jsonl").read_text().splitlines()
        return next(
            r for r in map(json.loads, rows) if r["id"] == "slippery_coin_00"
        ) | {"id": name}
    baseline = json.loads((root / (name + ".json")).read_text())["report"]
    return compact(name, baseline)


def check(root, rows, alignment=False):
    assert set(rows) == set(cases(alignment))
    if alignment:
        for a, b in zip(rows["center_first"], rows["orient_first"], strict=True):
            before, after = a["score"], b["score"]
            assert before.get("handoff", before) == after.get("handoff", after)
            assert a["offset_mm"] == b["offset_mm"]
            assert before["unsupported_steps"] == after["unsupported_steps"] == 0
            if b["tilt"]["applied_deg"] == 0:
                assert (
                    before == after and a["reference_sha256"] == b["reference_sha256"]
                )
    for name, (sample, mode) in cases(alignment).items():
        trials = rows[name]
        assert trials[1] == original(root, name)
        for row, interval in zip(trials, INTERVALS, strict=True):
            assert row["id"] == name
            assert row["sample"] == asdict(replace(sample, step_us=interval))
            if alignment:
                assert ("tilt" in row) == (mode == "orient") and "joint_stages" in row
            else:
                assert row["third"]["mode"] == mode
            score = row["score"]
            times = row["times_ms"]
            assert score["steps"] * interval == times["end"] * 1000
            assert score["passed"] == (not score["failures"])
            if score["passed"]:
                assert row["pickup_passed"] and row["handoff_passed"]
                assert score["unsupported_steps"] == 0
                if alignment:
                    assert row["left_released"] and score["left_max_n"] == 0
                    assert score["normal_deg"] <= 8 and score["error_mm"] <= 2.5
                    assert score["right_min_n"] > 0.03 and score["shared_ms"] >= 100
                else:
                    assert row["third"]["start_passed"] and row["third"]["released"]
                    assert score["right_max_n"] == 0
                    assert score["left_min_n"] > 0.05 and score["shared_ms"] > 100
                    assert score["error_mm"] < 1.5 and score["settling_mm"] < 0.2
            print(name, interval, score["steps"], score["passed"], score["failures"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("reports/skills"))
    p.add_argument("--out", type=Path, default=OUT / "timestep")
    p.add_argument("--report", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument(
        "--alignment", action="store_true", help="repeat the center/tilt pair"
    )
    p.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=2)
    a = p.parse_args()
    dest = a.report or (a.source if a.check else a.out)
    path = dest / ("alignment_timestep.json" if a.alignment else "timestep.json")
    if not a.check:
        rows = {name: [original(a.source, name)] for name in cases(a.alignment)}
        tasks = [
            (name, replace(sample, step_us=step), mode, a.out)
            for step in reversed(INTERVALS)
            if step != 125
            for name, (sample, mode) in cases(a.alignment).items()
        ]
        with ProcessPoolExecutor(
            max_workers=a.jobs, mp_context=mp.get_context("spawn")
        ) as pool:
            for result in pool.map(experiment, tasks):
                rows[result["id"]].append(result)
        for group in rows.values():
            group.sort(key=lambda x: -x["sample"]["step_us"])
        check(a.source, rows, a.alignment)
        dest.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    else:
        check(a.source, json.loads(path.read_text()), a.alignment)


if __name__ == "__main__":
    main()
