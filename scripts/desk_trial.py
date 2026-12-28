"""Blind continuous episodes, table to exchange to wrist-fixed turns."""

import argparse
import functools
import json
import multiprocessing as mp
from collections import Counter
from pathlib import Path
from time import monotonic

import numpy as np
from hand_stack import Mission
from pass_delay import MODES
from pass_judge import evaluate
from pass_path import OFFSET, Routes
from pass_skill import Handoff
from pen_protocol import checksum, dump
from pick_check import cases
from pick_episode import WEIGHTS, Device, trial
from pick_place import PRIOR, HandoverSolver
from pick_slide import slide
from pick_world import OUT, ROOT

ACTOR = ROOT / "models/desk_spin.npz"


def run(args, rows, index, moving):
    io = Device(moving=moving)
    io.trace_sensors = args.samples
    ik = HandoverSolver(io.model, prior=None if args.no_prior else PRIOR)
    actor = dict(np.load(args.actor))
    if getattr(args, "probe_load", None):
        from pass_load import KEYS

        if args.policy != "adaptive":
            raise ValueError("The probe study requires the base adaptive policy")
        with np.load(args.probe_load, allow_pickle=False) as extra:
            if tuple(extra.files) != KEYS or set(extra.files) & set(actor):
                raise ValueError("Unexpected probe weights")
            actor.update(extra)
    net = dict(np.load(args.pick))
    nudge = (
        functools.partial(slide, edge_guard=True)
        if getattr(args, "edge_guard", False)
        else slide
    )
    mission = Mission(pickups=args.pickups, attempts=args.attempts)
    observer = dict(np.load(args.sense)) if args.sense else None
    skill = Handoff(
        Routes(io.model),
        actor,
        ik,
        policy=args.policy,
        observer=observer,
        stop=args.stop,
        probe_timing=getattr(args, "probe_timing", None),
    )
    output = []
    variations = getattr(args, "grip_delta_mm_deg", None)
    prior_pair = None
    start = monotonic()
    try:
        for k, c in rows:
            if output and getattr(args, "isolated_planner", False):
                # The IK workspace also contains the opposite arm. Its previous
                # pose can change a Jacobian by roundoff across shuffled runs.
                # Isolate it per scene, never between attempts of one mission.
                ik = HandoverSolver(io.model, prior=None if args.no_prior else PRIOR)
                skill.planner = ik
                skill.routes = Routes(io.model)
                prior_pair = None
            if variations is not None and k // 2 != prior_pair:
                from pass_variation import VariedRoutes

                skill.routes = VariedRoutes(io.model, variations[k // 2])
                prior_pair = k // 2
            target = None
            if c["pair"] < args.record:
                target = args.out / (c["group"] + f"_{c['pair']}_{c['sign']:+d}.npz")
            r = trial(
                io,
                ik,
                net,
                c,
                mission=mission,
                save=target,
                binary=args.binary,
                nudge=nudge,
                offset=OFFSET,
                on_held=skill,
                guidance=args.guidance,
            )
            evaluate(io, r)
            if getattr(args, "landing_audit", False):
                from desk_landing import logged_score

                r["landing_audit"] = logged_score(r, io.audit)
            if getattr(args, "onset_audit", False):
                from desk_relief import onset

                r["onset_audit"] = onset(r, io.audit.q, io.audit.u)
            r["id"] = k
            if args.samples:
                from pass_samples import export

                export(io, r, args.out / "samples")
            output.append(r)
            with (args.out / f"part{index}.jsonl").open("a") as f:
                f.write(json.dumps(r, allow_nan=False) + "\n")
            if len(output) % 4 == 0 or len(output) == len(rows):
                print(
                    index,
                    len(output),
                    sum(a["transferred"] for a in output),
                    sum(a["success"] for a in output),
                    round(monotonic() - start, 1),
                    flush=True,
                )
    finally:
        io.close()
    return output


def stats(rows):
    result = {}
    for key in ["all", *dict.fromkeys(r["case"]["group"] for r in rows)]:
        a = [r for r in rows if key == "all" or r["case"]["group"] == key]
        both = {}
        for r in a:
            token = (r["case"]["group"], r["case"]["pair"])
            both[token] = both.get(token, 0) + int(r["success"])
        result[key] = dict(
            n=len(a),
            both=sum(v == 2 for v in both.values()),
            within=[
                sum(
                    r["success"] and any(s["success"] for s in r["spin"][:k]) for r in a
                )
                for k in (1, 2, 3)
            ],
            by_sign=[
                sum(r["success"] and r["case"]["sign"] == k for r in a) for k in (-1, 1)
            ],
            median_time_ms=float(np.median([r["elapsed_ms"] for r in a])),
            regripped=sum(r["regrips"] > 0 for r in a),
            nudged=sum(r["nudges"] > 0 for r in a),
            failed=dict(Counter(r["reason"] for r in a if not r["success"])),
            **{
                k: sum(r[k] for r in a)
                for k in [
                    "declared",
                    "safe",
                    "acquired",
                    "transferred",
                    "five",
                    "success",
                ]
            },
        )
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--pick", type=Path, default=WEIGHTS)
    ap.add_argument("--actor", type=Path, default=ACTOR)
    ap.add_argument(
        "--probe-load", type=Path, help="Optional load estimate on missing images"
    )
    ap.add_argument("--record", type=int, default=0)
    ap.add_argument("--pickups", type=int, default=3)
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--seed", type=int, default=6924841)
    ap.add_argument(
        "--groups",
        default="opposite=48,mixed=48,hardware=16,boundary=12,roll=12,drop=16",
    )
    ap.add_argument("--cases", type=Path)
    ap.add_argument(
        "--edge-guard",
        action="store_true",
        help="Allow axial tip draw before an unsafe sweep",
    )
    ap.add_argument(
        "--guidance",
        choices=["fixed", "last", "predict", "long", "loose"],
        default="predict",
    )
    ap.add_argument("--binary", action="store_true")
    ap.add_argument(
        "--policy",
        choices=["adaptive", "forget", "slow", "entry", "no_pulse", *MODES],
        default="adaptive",
    )
    ap.add_argument("--no-prior", action="store_true")
    ap.add_argument("--sense", type=Path)
    ap.add_argument(
        "--stop",
        action="store_true",
        help="Permit a retained, sensor-confirmed sequence to end the trial",
    )
    ap.add_argument(
        "--grip-seed",
        type=int,
        help="Vary the handover target physically. Pairs receive identical variations.",
    )
    ap.add_argument(
        "--isolated-planner",
        action="store_true",
        help="Build a fresh IK workspace at each new scene, preserving all retries.",
    )
    ap.add_argument(
        "--landing-audit",
        action="store_true",
        help="Record drops, fresh holds and matched decision prefixes after the episode",
    )
    ap.add_argument(
        "--onset-audit",
        action="store_true",
        help="Record first action prefix after the episode",
    )
    ap.add_argument("--samples", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT / "desk")
    args = ap.parse_args()
    if args.stop and not args.sense:
        args.sense = ROOT / "models/turn_sense.npz"
    data = (
        json.loads(args.cases.read_text())
        if args.cases
        else cases(
            args.seed,
            {k: int(n) for k, n in (x.split("=") for x in args.groups.split(","))},
        )
    )
    moving = any("disturbance" in c for c in data)
    variation = {}
    if args.grip_seed is not None:
        from pass_variation import perturbations

        args.grip_delta_mm_deg = perturbations(args.grip_seed, data)
        variation = {
            "grip_seed": args.grip_seed,
            "grip_delta_mm_deg": args.grip_delta_mm_deg,
        }
    args.out.mkdir(parents=True, exist_ok=True)
    if args.samples:
        (args.out / "samples").mkdir(exist_ok=True)
    if list(args.out.glob("*.jsonl")):
        raise FileExistsError("Select a clean output directory")
    dump(
        args.out / "protocol.json",
        {
            "cases": data,
            **({"case_file": checksum(args.cases)} if args.cases else {}),
            **({"edge_guard": True} if args.edge_guard else {}),
            **({"landing_audit": True} if args.landing_audit else {}),
            **({"onset_audit": True} if args.onset_audit else {}),
            "seed": args.seed,
            "moving": moving,
            "pick": checksum(args.pick),
            "actor": checksum(args.actor),
            **({"probe_load": checksum(args.probe_load)} if args.probe_load else {}),
            "guidance": args.guidance,
            "offset": OFFSET,
            "pickups": args.pickups,
            "attempts": args.attempts,
            "binary": args.binary,
            "policy": args.policy,
            "observer": checksum(args.sense) if args.sense else None,
            "stop_on_confidence": args.stop,
            "carry_prior": None if args.no_prior else checksum(PRIOR),
            **variation,
            **({"isolated_planner": True} if args.isolated_planner else {}),
        },
    )
    parts = [
        (args, list(enumerate(data))[i :: args.jobs], i, moving)
        for i in range(args.jobs)
    ]
    if args.jobs > 1:
        with mp.get_context("spawn").Pool(args.jobs) as pool:
            result = pool.starmap(run, parts)
    else:
        result = [run(*parts[0])]
    rows = sorted([r for item in result for r in item], key=lambda r: r["id"])
    assert [r["case"] for r in rows] == data
    metrics = stats(rows)
    dump(args.out / "metrics.json", metrics)
    (args.out / "results.jsonl").write_text(
        "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows)
    )
    for i in range(args.jobs):
        (args.out / f"part{i}.jsonl").unlink(missing_ok=True)
    print(metrics, flush=True)


if __name__ == "__main__":
    main()
