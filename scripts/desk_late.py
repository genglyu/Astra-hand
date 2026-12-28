"""Paired single-exposure fault test, including deterministic recovery of ID 81.

The same unmodified scene generator and desk_trial.run carry out all missions.
Original ID 81 is reserved for diagnostics and never included in the new pairs.
"""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
from desk_evidence import check_episode, checked_audit
from desk_resume import capture, existing
from desk_trial import ACTOR, PRIOR, WEIGHTS, run
from hand_audit import replay
from hand_stats import read
from pass_late import MODES
from pen_protocol import checksum, dump
from pick_check import cases
from pick_world import OUT, ROOT, build

SEED = 39103913
ORIGINAL = "3917cf3246a0f50a554eb8f29eed934984d8a167cba8e04947e42168613f968e"
DATA = "55d3a9598e4725e9e191b364a4bc648e1c8bff1bc4fc7a0a96132c5638b8def0"
POLICY = "23f6dae350971e7f82da5e8c701a72d65f033064dccb1a6e3dbab39d73dbf498"
SENSE = ROOT / "models/turn_sense.npz"
SHARDS = ("original", "even", "odd")


def specs(root, shard, mode):
    cfg = {
        "cases": cases(
            39102683,
            {"hardware": 32, "recovery": 8, "mixed": 2, "opposite": 2, "roll": 2},
        ),
        "seed": 39102683,
        "moving": True,
        "pick": checksum(WEIGHTS),
        "actor": checksum(ACTOR),
        "guidance": "predict",
        "offset": -34.0,
        "pickups": 3,
        "attempts": 3,
        "binary": False,
        "policy": "relieve",
        "observer": checksum(SENSE),
        "stop_on_confidence": True,
        "carry_prior": checksum(PRIOR),
    }
    encoded = (
        json.dumps(cfg, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    ).encode()
    assert hashlib.sha256(encoded).hexdigest() == ORIGINAL
    assert checksum(Path(__file__).with_name("pass_late.py")) == POLICY
    assert shard in SHARDS and mode in MODES
    folder = root / "late" / shard / mode
    ids = [81]
    if shard != "original":
        datafile = root / "late/cases.json"
        assert checksum(datafile) == DATA
        rows = read(datafile)
        assert rows == cases(SEED, {"opposite": 16})
        ids = [i for i in range(32) if (i // 2) % 2 == int(shard == "odd")]
        cfg.update(
            cases=rows,
            seed=SEED,
            moving=False,
            isolated_planner=True,
            case_file=DATA,
            timing_sha256=POLICY,
            egl="10_nvidia.json",
        )
    cfg.update(landing_audit=True, onset_audit=True, selected_ids=ids, timing=mode)
    opt = SimpleNamespace(
        **(
            cfg
            | {
                "out": folder,
                "record": 16,
                "samples": False,
                "pick": WEIGHTS,
                "actor": ACTOR,
                "sense": SENSE,
                "no_prior": False,
                "stop": cfg["stop_on_confidence"],
                "probe_timing": None if mode == "ontime" else mode,
            }
        )
    )
    return cfg, opt


def prepare(root):
    base = root / "late"
    base.mkdir(exist_ok=True, parents=True)
    f = base / "cases.json"
    if not f.exists():
        dump(f, cases(SEED, {"opposite": 16}))
    for shard in SHARDS:
        for mode in MODES:
            cfg, opt = specs(root, shard, mode)
            opt.out.mkdir(exist_ok=True, parents=True)
            path = opt.out / "protocol.json"
            if not path.exists():
                dump(path, cfg)
            assert read(path) == cfg
    print("Frozen 16 pairs", checksum(f))


def records(folder, cfg):
    assert read(folder / "protocol.json") == cfg
    rows = list(map(json.loads, (folder / "results.jsonl").read_text().splitlines()))
    assert [r["id"] for r in rows] == cfg["selected_ids"]
    for row in rows:
        assert row["case"] == cfg["cases"][row["id"]]
        check_episode(row, cfg)
        assert (folder / capture(row["case"])).is_file()
        events = [e for e in row["events"] if e["state"] == "spin"]
        for j, event in enumerate(events):
            tested = j == 0 and cfg["timing"] != "ontime"
            assert ("probe_timing" in event) == tested
            if tested and cfg["timing"] == "hold":
                from desk_hold import check_window

                check_window(event)
                continue
            if tested:
                clock = event["probe_timing"]
                assert clock["mode"] == cfg["timing"] and clock["arrivals"] == [
                    0,
                    40,
                    111,
                ]
                assert not clock["visible_at_80"][2]
                assert clock["decision"] != "pending"
                if cfg["timing"] == "late":
                    assert clock["decision"] == "disabled"
                if clock["decision"] == "used":
                    assert clock["mode"] == "preview" and clock["visible_at_80"] == [
                        True,
                        True,
                        False,
                    ]
                    assert np.shape(clock["predicted_px"]) == (2, 2)
    return rows


def acquire(cfg, opt):
    folder = opt.out
    protocol = folder / "protocol.json"
    assert read(protocol) == cfg
    final = folder / "results.jsonl"
    if final.is_file():
        records(folder, cfg)
        print("Already complete", folder, flush=True)
        return
    if not (
        os.getenv("MUJOCO_GL") == "egl"
        and os.getenv("__EGL_VENDOR_LIBRARY_FILENAMES", "").endswith("/10_nvidia.json")
        and os.getenv("LIBGL_ALWAYS_SOFTWARE") != "1"
    ):
        raise ValueError("Select PEN_GL=nvidia to reproduce this trial")
    parts = sorted(folder.glob("part*.jsonl"))
    previous = existing(parts, cfg, opt)
    ids = cfg["selected_ids"]
    assert set(previous).issubset(ids)
    missing = [(i, cfg["cases"][i]) for i in ids if i not in previous]
    batch = max((int(p.stem[4:]) for p in parts), default=-1) + 1
    while (folder / f"incomplete_{batch}").exists():
        batch += 1
    for i, c in missing:
        f = folder / capture(c)
        if f.exists():
            saved = folder / f"incomplete_{batch}"
            saved.mkdir(exist_ok=True)
            shutil.move(f, saved / f.name)
    print(
        "Starting",
        folder,
        "retained",
        len(previous),
        "remaining",
        len(missing),
        flush=True,
    )
    if missing:
        done = run(opt, missing, batch, cfg["moving"])
        assert [r["id"] for r in done] == [i for i, c in missing]
        previous.update({r["id"]: r for r in done})
    assert set(previous) == set(ids)
    temp = folder / "results.tmp"
    temp.write_text(
        "".join(json.dumps(previous[i], allow_nan=False) + "\n" for i in ids)
    )
    temp.replace(final)
    records(folder, cfg)


def replay_all(folder, cfg, verify_again=False):
    rows = records(folder, cfg)
    lookup = {r["id"]: r for r in rows}
    audit = folder / "audit.json"
    if audit.exists():
        checked_audit(folder, lookup)
        if not verify_again:
            print("Already replayed", folder, flush=True)
            return
    model = build(visual=True, moving=cfg["moving"])
    d = mj.MjData(model)
    base = (model.actuator_gainprm.copy(), model.actuator_biasprm.copy())
    results = []
    for row in rows:
        src = folder / capture(row["case"])
        result = replay(model, d, base, row, src)
        print(
            folder.name,
            result["id"],
            result["duration_ms"],
            max(result["max_error"].values()),
            flush=True,
        )
        results.append(result)
    doc = {
        "version": mj.__version__,
        "n": len(results),
        "protocol_sha256": checksum(folder / "protocol.json"),
        "world": checksum(Path(__file__).with_name("pick_world.py")),
        "total_ms": sum(r["duration_ms"] for r in results),
        "gravity": model.opt.gravity.tolist(),
        "timestep": model.opt.timestep,
        "cases": results,
    }
    if audit.exists():
        assert doc == read(audit), "Replay differs from the saved audit"
        print("Independent replay matched the saved audit", folder, flush=True)
        return
    temp = folder / "audit.tmp"
    dump(temp, doc)
    temp.replace(audit)
    checked_audit(folder, lookup)


def main():
    if not __debug__:
        raise RuntimeError("Protocol assertions must be enabled")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=("prepare", "collect", "audit", "report"))
    p.add_argument("shard", nargs="?", choices=(*SHARDS, "all"), default="all")
    p.add_argument("mode", nargs="?", choices=(*MODES, "all"), default="all")
    p.add_argument("--root", type=Path, default=OUT)
    p.add_argument(
        "--verify-again",
        action="store_true",
        help="Re-integrate and compare with the saved audit without replacing it",
    )
    opt = p.parse_args()
    if opt.verify_again and opt.operation != "audit":
        p.error("--verify-again requires audit")
    if opt.operation == "report" and (
        opt.shard not in ("all", "original") or opt.mode != "all"
    ):
        p.error("Report the pilot or all three complete timing conditions")
    if opt.operation == "prepare":
        prepare(opt.root)
        return
    if opt.operation == "report":
        from desk_late_scores import report

        report(opt.root, original_only=opt.shard == "original")
        return
    for shard in SHARDS if opt.shard == "all" else (opt.shard,):
        for mode in MODES if opt.mode == "all" else (opt.mode,):
            cfg, args = specs(opt.root, shard, mode)
            with (args.out / "protocol.json").open() as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if opt.operation == "collect":
                    acquire(cfg, args)
                else:
                    replay_all(args.out, cfg, opt.verify_again)


if __name__ == "__main__":
    main()
