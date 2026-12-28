"""One causal controller, two starting finger pairs, shared object memory.

A new random grasp is supplied externally between attempts. This experiment
does not model finger-to-finger transfer during an attempt.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from hand import ROOT
from pen_bench import NAMES, load, signed
from pen_judge import EDGE, digest
from pen_lab import BASE
from pen_live import Live, replay
from pen_protocol import checksum, dump, protocol
from pen_shift import report
from pen_slots import OFFSET, PERM, UPPER, state

DUO = ROOT / "models/pen_pairs.npz"
DST = BASE / "pairs"
MENU = ("index_middle", "alternate", "reset")


def combine(turn="upperturn", closed=None, follow=None):
    upper = load("upper2")
    turns = load(turn)
    for k in upper.keys() & turns.keys():
        assert np.array_equal(upper[k], turns[k])
    upper.update(turns)
    if closed:
        for k, v in load(closed).items():
            if k.startswith(NAMES):
                upper["held_" + k] = v
            elif k.startswith(("grip_", "enter_")):
                upper[k] = v
            else:
                assert np.array_equal(upper[k], v)
        upper.update(load(follow))
    net = dict(np.load(EDGE))
    net.update({"up_" + k: v for k, v in upper.items()})
    net.update(upper_start=UPPER[:22], upper_offset=OFFSET, upper_permutation=PERM)
    return net


def save(net, name):
    np.savez_compressed(name, **net)
    n = sum(
        net[k[:-6] + t + str(i)].size
        for k in net
        if k.endswith("_layers")
        for t in ("w", "b")
        for i in range(int(net[k]))
    )
    meta = {
        "weights": checksum(name),
        "bytes": name.stat().st_size,
        "learned_parameters": n,
        "open_epoch": int(net["up_stage1_epoch"]),
        "turn_epoch": int(net["up_turn_epoch"]),
    }
    print(meta)
    dump(BASE / (name.stem + ".json"), meta)


def place(case, mode, i):
    upper = mode == "index_middle" or (case["pair"] + i) % 2 == 0
    x = np.asarray(case["x"][i])
    return (state(x) if upper else x), upper


def stats(rows):
    result = report(rows)
    for name, upper in (("ring_pinky", False), ("index_middle", True)):
        sub = [r for r in rows if r["upper"] == upper]
        if sub:
            result["using_" + name] = {
                "attempts": [sum(r["index"] == i for r in sub) for i in range(3)],
                "success": [
                    sum(r["index"] == i and r["success"] for r in sub) for i in range(3)
                ],
                "initial_overlaps": sum(
                    "overlap_at_start" in r["reasons"] for r in sub
                ),
                "command_violations": sum(r["command_violations"] for r in sub),
            }
    return result


def run(opt):
    folder = opt.folder
    folder.mkdir(parents=True, exist_ok=True)
    net = dict(np.load(opt.model))
    plan = protocol(opt.seed, {"opposite": opt.pairs, "mixed": opt.pairs})
    plan.update(
        conditions=list(MENU),
        model=checksum(opt.model),
        extra="Index/middle on all three attempts, or alternate index/middle with ring/pinky using the parity of pair+attempt. Reset repeats those exact poses without object history. Slot choice by the initial joint reading only. No finger pair input.",
        runner=checksum(Path(__file__)),
        selector=checksum(ROOT / "scripts/pen_delay.py"),
    )
    path = folder / "protocol.json"
    if path.exists():
        assert plan == json.loads(path.read_text())
    else:
        dump(path, plan)
    rig = Live(net)
    tic = time.monotonic()
    summary = {}
    try:
        for mode in MENU:
            dst = folder / mode
            dst.mkdir(exist_ok=True)
            path = dst / "result.jsonl"
            file = dst / "records.npz"
            if path.exists() and file.exists():
                rows = [json.loads(t) for t in path.read_text().splitlines()]
            else:
                rows = []
                raw = []
                for case in plan["cases"]:
                    pair = case["pair"]
                    for s in (-1, 1):
                        prior = None
                        for i in range(3):
                            x, requested = place(case, mode, i)
                            z = signed(case, s)
                            keep = (
                                pair == 0
                                and case["group"] == "opposite"
                                and mode != "reset"
                            )
                            result, data = rig.play(
                                z, x, case["seeds"][i], prior, frames=keep
                            )
                            assert requested == result["upper"]
                            result.update(
                                pair=pair,
                                sign=s,
                                z=z,
                                index=i,
                                mode=mode,
                                group=case["group"],
                            )
                            if mode != "reset":
                                prior = result["memory_out"]
                            rows.append(result)
                            raw.append((data["pixels"], data["encoders"]))
                            if keep:
                                np.savez_compressed(
                                    dst / f"opposite_{s:+d}_{i}.npz", **data
                                )
                    if pair % 10 == 0:
                        print(
                            mode,
                            case["group"],
                            pair,
                            round(time.monotonic() - tic),
                            flush=True,
                        )
                path.write_text(
                    "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows)
                )
                p, q = zip(*raw, strict=True)
                np.savez_compressed(file, pixels=p, encoders=q)
            raw = dict(np.load(file))
            assert len(rows) == 12 * opt.pairs
            prior = None
            for j, r in enumerate(rows):
                if not r["index"] or mode == "reset":
                    prior = None
                if j % 6 == 0:
                    assert rows[j + 3]["initial_frame"] == r["initial_frame"]
                    assert rows[j + 3]["initial_command"] == r["initial_command"]
                assert prior == r["memory_in"]
                cmd, prior = replay(
                    net, None, "nominal", raw["pixels"][j], raw["encoders"][j], prior
                )
                assert prior == r["memory_out"] and digest(cmd) == r["actions_sha256"]
            first = [r["actions_sha256"] for r in rows if not r["index"]]
            if mode == "alternate":
                same = first
            elif mode == "reset":
                assert same == first
            summary[mode] = stats(rows)
            summary[mode]["verified"] = len(rows)
            print(mode, summary[mode]["all"], flush=True)
            dump(folder / "metrics.json", summary)
    finally:
        rig.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=DST)
    p.add_argument("--pairs", type=int, default=48)
    p.add_argument("--model", type=Path, default=DUO)
    p.add_argument("--seed", type=int, default=35062849)
    p.add_argument("--freeze", action="store_true")
    opt = p.parse_args()
    if opt.freeze:
        save(combine(), opt.model)
    else:
        run(opt)
