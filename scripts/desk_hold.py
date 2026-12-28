"""A bounded one-frame hold after a single late result. No reset within a trial."""

import argparse
import fcntl
from pathlib import Path

import desk_late
from pass_hold import WAIT
from pen_protocol import checksum, dump
from pick_check import cases
from pick_world import OUT

SPLITS = {
    "diagnostic": (desk_late.SEED, 16, desk_late.DATA, ("hold",)),
    "independent": (
        39104041,
        12,
        "3a398a232565f45d56e95a827199068013b5f3db519d744f2b26380f8644d49b",
        ("ontime", "late", "hold"),
    ),
}
FROZEN = "2bf0e1e9ce7d7081197e2dde7ad5721c4209a225cd64ef4cf6501af2af9a759e"


def check_window(event):
    clock = event["probe_timing"]
    assert event["probe_ms"] == 120 and clock["mode"] == "hold"
    assert clock["arrivals"] == [0, 40, 111, 120]
    assert clock["exposures"] == [-20, 20, 60, 100]
    assert clock["wait_ms"] == WAIT == 40
    assert clock["selected_exposures"] == [20, 60, 100]
    assert clock["selected_encoders"] == list(range(40, 121, 8))
    assert len(clock["visible_at_80"]) == len(clock["selected_valid"]) == 3
    assert not clock["visible_at_80"][2]
    assert clock["visible_at_80"][1] == clock["selected_valid"][0]
    assert event["probe_valid"] == sum(clock["selected_valid"])


def spec(root, split, mode):
    seed, pairs, sha, allowed = SPLITS[split]
    assert mode in allowed
    assert checksum(Path(__file__).with_name("pass_hold.py")) == FROZEN
    cfg, opt = desk_late.specs(root, "original", "late" if mode == "hold" else mode)
    folder = root / "hold" / split
    src = folder / "cases.json"
    assert checksum(src) == sha
    rows = desk_late.read(src)
    assert rows == cases(seed, {"opposite": pairs})
    cfg.update(
        seed=seed,
        cases=rows,
        case_file=sha,
        selected_ids=list(range(2 * pairs)),
        moving=False,
        isolated_planner=True,
        egl="10_nvidia.json",
        timing=mode,
        wait_ms=WAIT if mode == "hold" else 0,
        hold_sha256=FROZEN,
        delayed_policy_sha256=desk_late.POLICY,
    )
    opt.out = folder / mode
    opt.isolated_planner = True
    opt.record = pairs
    opt.moving = False
    opt.probe_timing = mode if mode != "ontime" else None
    return cfg, opt


def prepare(root):
    for split, (seed, pairs, sha, allowed) in SPLITS.items():
        folder = root / "hold" / split
        folder.mkdir(exist_ok=True, parents=True)
        src = folder / "cases.json"
        if not src.is_file():
            dump(src, cases(seed, {"opposite": pairs}))
        assert checksum(src) == sha
        print(split, pairs, "pairs", sha, flush=True)
        for mode in allowed:
            cfg, opt = spec(root, split, mode)
            opt.out.mkdir(exist_ok=True, parents=True)
            f = opt.out / "protocol.json"
            if not f.is_file():
                dump(f, cfg)
            assert desk_late.read(f) == cfg


def main():
    if not __debug__:
        raise RuntimeError("Protocol checks are required")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=("prepare", "collect", "audit", "report"))
    p.add_argument("split", nargs="?", choices=(*SPLITS, "all"), default="all")
    p.add_argument(
        "mode", nargs="?", choices=("hold", "late", "ontime", "all"), default="all"
    )
    p.add_argument("--root", type=Path, default=OUT)
    p.add_argument("--verify-again", action="store_true")
    args = p.parse_args()
    if args.verify_again and args.operation != "audit":
        p.error("--verify-again requires audit")
    if args.operation == "prepare":
        prepare(args.root)
        return
    if args.operation == "report":
        from desk_hold_scores import report

        report(args.root, args.split)
        return
    for split in SPLITS if args.split == "all" else (args.split,):
        modes = SPLITS[split][-1]
        if args.mode != "all":
            if args.mode not in modes:
                p.error("The diagnostic split reuses the ontime and late tests")
            modes = (args.mode,)
        for mode in modes:
            cfg, opt = spec(args.root, split, mode)
            with (opt.out / "protocol.json").open() as f:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if args.operation == "collect":
                    desk_late.acquire(cfg, opt)
                else:
                    desk_late.replay_all(opt.out, cfg, args.verify_again)


if __name__ == "__main__":
    main()
