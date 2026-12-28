"""Recover interrupted frozen studies without changing completed scenes or IDs.

Run only after the initial writer has stopped. New results go into a distinct
part file. Keep the original protocol, every old part, and any unfinished
archive for inspection. A completed (even unsuccessful) row is never retried.
"""

import argparse
import fcntl
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import desk_landing
import desk_relief
import desk_sweep
import desk_trial
import pick_check
from desk_evidence import (
    COMPARE,
    CORNERS,
    EDGES,
    GRIPS,
    PROBES,
    RESPONSE,
    check_episode,
    grip_seed,
    protocol,
)
from hand_stats import read
from pass_path import OFFSET
from pass_variation import perturbations
from pen_protocol import checksum, dump
from pick_corner import TASK_PAIRS, TASK_SEED, corner_cases
from pick_place import PRIOR
from pick_world import OUT, ROOT

KINDS = (
    "desk",
    "smoke",
    *COMPARE,
    *("response/" + name for name in RESPONSE),
    *CORNERS,
    *GRIPS,
    *PROBES,
    *EDGES,
    *desk_sweep.RUNS,
    *desk_relief.RUNS,
)


def options(kind, folder, cfg):
    grip = ROOT / "models/pinch.npz"
    if kind in CORNERS:
        guarded = kind == "corners/guard"
        expected = {
            "cases": corner_cases(),
            "seed": 39102737,
            "case_file": checksum(folder.parent / "cases.json"),
            "groups": {"corner": len(corner_cases())},
            "weights": checksum(grip),
            "for_transfer": True,
            "fixed": False,
            "observer": None,
            "binary": False,
            "offset": OFFSET,
            "slide": True,
            **({"edge_guard": True} if guarded else {}),
            "shapes": checksum(ROOT / "models/table_grips.npz"),
            "guidance": "predict",
            "period": 32,
            "delay": 24,
        }
        assert cfg == expected
        return SimpleNamespace(
            **(
                cfg
                | {
                    "out": folder,
                    "record": 1,
                    "record_rows": 0,
                    "edge_guard": guarded,
                    "weights": grip,
                    "moving": False,
                    "samples": False,
                }
            )
        )
    seed, sizes = (
        (26122873, {"opposite": 1, "roll": 1}) if kind == "smoke" else protocol(kind)
    )
    actor = (
        ROOT
        / "models"
        / ("training/desk_regularized.npz" if kind == "pulse" else "desk_spin.npz")
    )
    sense = ROOT / "models/turn_sense.npz"
    study = kind.startswith("response/") or kind in desk_relief.RUNS
    expected = {
        "cases": desk_sweep.sweep_cases()
        if kind in desk_sweep.RUNS
        else corner_cases(TASK_SEED, TASK_PAIRS)
        if kind in EDGES
        else pick_check.cases(seed, sizes),
        "seed": seed,
        "moving": "roll" in sizes,
        "pick": checksum(grip),
        "actor": checksum(actor),
        "observer": checksum(sense),
        "guidance": "predict",
        "offset": OFFSET,
        "pickups": 3,
        "attempts": 3,
        "binary": False,
        "policy": kind.split("/")[-1]
        if study or kind in ("forget", "slow")
        else "adaptive",
        "stop_on_confidence": kind in ("stop", "sweep/sensor")
        or study
        or kind in (*GRIPS, *PROBES, *EDGES),
        "carry_prior": checksum(PRIOR),
    }
    probe = None
    if kind == "probe/fused":
        probe = ROOT / "models/training/probe_load.npz"
        expected["probe_load"] = checksum(probe)
    if kind in (*GRIPS, *PROBES, *EDGES, *desk_sweep.RUNS, *desk_relief.RUNS):
        expected.update(isolated_planner=True)
    if kind in desk_relief.RUNS:
        file = folder.parent / "cases.json"
        desk_relief.check_frozen(file)
        expected.update(case_file=checksum(file), onset_audit=True, landing_audit=True)
    if kind in desk_sweep.RUNS:
        expected.update(landing_audit=True)
    if kind in (*EDGES, *desk_sweep.RUNS):
        expected["case_file"] = checksum(folder.parent / "cases.json")
        if kind in ("corner_spin/guard", *desk_sweep.RUNS):
            expected["edge_guard"] = True
    target_seed = grip_seed(kind)
    if target_seed is not None:
        expected.update(
            grip_seed=target_seed,
            grip_delta_mm_deg=perturbations(target_seed, expected["cases"]),
        )
    assert cfg == expected, "frozen protocol or model differs"
    return SimpleNamespace(
        **(
            cfg
            | {
                "out": folder,
                "record": 1,
                "pick": grip,
                "actor": actor,
                "sense": sense,
                "samples": kind in ("desk", "smoke", *PROBES),
                "probe_load": probe,
                "no_prior": False,
                "stop": cfg["stop_on_confidence"],
            }
        )
    )


def capture(case):
    return f"{case['group']}_{case['pair']}_{case['sign']:+d}.npz"


def existing(parts, cfg, opt):
    rows = {}
    for part in parts:
        lines = part.read_bytes().splitlines(keepends=True)
        for index, line in enumerate(lines):
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                # A write torn before the final newline has no committed row.
                if index + 1 != len(lines) or line.endswith(b"\n"):
                    raise
                print("Incomplete final line preserved", part)
                continue
            i = row["id"]
            assert type(i) is int and 0 <= i < len(cfg["cases"]) and i not in rows
            case = cfg["cases"][i]
            assert row["case"] == case
            if "actor" in cfg:
                check_episode(row, cfg)
                if cfg.get("landing_audit"):
                    desk_landing.verify(row, opt.out)
                if cfg.get("onset_audit"):
                    desk_relief.verify(row, opt.out)
            else:
                assert row["success"] == (
                    row["declared"] and row["held"] and row["safe"]
                )
            if case["pair"] < opt.record:
                assert (opt.out / capture(case)).is_file()
            if opt.samples:
                for j, turn in enumerate(row["spin"]):
                    if "interrupted" not in turn["reasons"]:
                        assert (opt.out / "samples" / f"{i:05d}_{j}.npz").is_file()
            rows[i] = row
    return rows


def restore(folder, kind, preview=False):
    if not __debug__:
        raise RuntimeError("Recovery requires protocol assertions")
    final = folder / "results.jsonl"
    if final.exists():
        raise FileExistsError(final)
    cfg = read(folder / "protocol.json")
    opt = options(kind, folder, cfg)
    parts = sorted(folder.glob("part*.jsonl"))
    rows = existing(parts, cfg, opt)
    missing = [(i, c) for i, c in enumerate(cfg["cases"]) if i not in rows]
    if kind in CORNERS and [i for i, _ in missing] != list(
        range(len(rows), len(cfg["cases"]))
    ):
        raise ValueError("Expected a single-worker corner checkpoint")
    print("Retained", len(rows), "unfinished", len(missing), flush=True)
    if preview:
        return
    index = max((int(p.stem[4:]) for p in parts), default=-1) + 1
    archive = folder / f"recovery_{index}"
    while archive.exists():
        index += 1
        archive = folder / f"recovery_{index}"
    archive.mkdir()
    dump(
        archive / "history.json",
        {
            "protocol_sha256": checksum(folder / "protocol.json"),
            "parts": {p.name: checksum(p) for p in parts},
            "missing": [i for i, _ in missing],
        },
    )
    for i, c in missing:
        for f in [folder / capture(c), *(folder / "samples").glob(f"{i:05d}_*.npz")]:
            if f.exists():
                shutil.move(f, archive / f.name)
    if missing and kind in CORNERS:
        opt.part_index = index
        pick_check.chunk((opt, [case for i, case in missing], len(rows), 1))
    elif missing:
        desk_trial.run(opt, missing, index, cfg["moving"])
    merged = existing(sorted(folder.glob("part*.jsonl")), cfg, opt)
    ordered = [merged[i] for i in range(len(cfg["cases"]))]
    report = pick_check.stats(ordered) if kind in CORNERS else desk_trial.stats(ordered)
    dump(archive / "metrics.json", report)
    staged = archive / "results.jsonl"
    staged.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in ordered))
    (archive / "metrics.json").replace(folder / "metrics.json")
    staged.replace(final)
    print("Complete", report["all"]["success"], "/", len(ordered))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=KINDS)
    p.add_argument("--root", type=Path, default=OUT)
    p.add_argument("--preview", action="store_true")
    a = p.parse_args()
    folder = a.root / ("desk" if a.kind == "smoke" else a.kind)
    with (folder / "protocol.json").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        restore(folder, a.kind, a.preview)
