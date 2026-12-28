"""Keep the last pose for one second after a failed transfer confirmation."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from skill_audit import reconstruct
from skill_coins import conditions
from skill_continue import NextPass, carried
from skill_cycles import FOLLOW_SEED, title
from skill_drive import Block
from skill_entry import actuator_check, replay, save, sha
from skill_exchange import drive
from skill_return import BothEyes, unpack
from skill_world import OUT
from wrist_profile import DIAMETER
from wrist_review import pair

CASES = ("random_coin_01", "slippery_coin_01")
DURATION = 1000
PERIOD = 250


class ObserveStop(NextPass):
    def __init__(self):
        super().__init__(mode="brake")
        self.log.update(fusion=True, orient=True)

    def run(self):
        # Forward the whole policy, including its original decision to stop.
        task = super().run()
        block = next(task)
        while True:
            reply = yield block
            try:
                block = task.send(reply)
            except StopIteration:
                break
        if block.stage != "demo_open" or self.log["outcome"] not in (
            "demo_open_gap",
            "demo_open_rgb",
        ):
            return
        # No motion, no new grasp. Keep the delayed finger brake active and
        # sample two wrist frames at each decision boundary without resuming.
        arm, hand = block.path
        still = np.zeros((3, PERIOD + 1, arm.shape[-1]))
        still[0] = arm[0, -1]
        assert np.max(np.abs(arm[1:, -1])) < 1e-8
        held = Block(
            "demo_pause",
            (still, np.tile(hand[-1], (PERIOD // 2, 1))),
            (120, 40),
            left_brake=block.left_brake,
        )
        self.log["pause"] = []
        for _ in range(DURATION // PERIOD):
            r = yield held
            rows = self.measurements(r, held.stage)
            gaps = [row["gap_mm"] for row in rows]
            ok = pair(
                *(row["reading"]["left"] for row in rows), "pinch"
            ) and not np.array_equal(*(unpack(f)["left"] for f in r.frames))
            self.log["pause"].append(
                {
                    "ms": r.tick,
                    "readings": rows,
                    "vision_ok": bool(ok),
                    "width_ok": max(abs(g - DIAMETER) for g in gaps) < 0.25,
                }
            )


def experiment(key, sample, eyes, source, dest):
    policy = ObserveStop()
    dev, t, digest, clips = drive(sample, eyes, policy, cycle=True, prepare_brake=True)
    tape = dev.trace.finish(dev.d)
    p = policy.log
    assert "demo_pause" in t and t["end"] - t["demo_pause"] == DURATION
    # Only now read the original trajectory report or use prop/contact data.
    original = json.loads((source / (key + ".json")).read_text())
    assert original["sample"] == asdict(sample)
    assert original["policy"] == {k: v for k, v in p.items() if k != "pause"}
    assert original["times_ms"] == {
        k: v for k, v in t.items() if k not in ("end", "demo_pause")
    } | {"end": t["demo_pause"]}
    split = t["demo_pause"] * dev.N
    frames = int(np.sum(tape["camera_ms"] < t["demo_pause"]))
    prefix = {}
    for k, stop in (
        ("qpos", split + 1),
        ("ctrl", split),
        ("rgb", frames),
        ("force", split),
        ("depth_mm", split),
    ):
        prefix[k] = sha(tape[k][:stop])
    for k, name in (("qpos", "state"), ("ctrl", "control"), ("rgb", "camera")):
        assert prefix[k] == original["score"][name + "_sha256"]
    pause = {k: tape[k][split:] for k in ("qpos", "ctrl", "qvel", "force", "depth_mm")}
    q, f = pause["qpos"], pause["force"]
    displacement = carried(dev.m, q)
    rate, excess, bad = actuator_check(dev.m, pause)
    record = {
        "sample": asdict(sample),
        "policy": p,
        "times_ms": t,
        "reference_sha256": digest,
        "clips": clips,
    }
    # Regenerate the controller from RGB and all 73 robot joints. Reconstruct
    # every physical step separately from the complete motor stream.
    commands = []
    replayed, times, reference = replay(
        ObserveStop(),
        tape["qpos"][:, :73].copy(),
        dev.N,
        tape["camera_ms"],
        tape["rgb"],
        commands=commands,
        dual=True,
    )
    assert times == t and reference == digest and replayed.log == p
    np.testing.assert_array_equal(
        np.repeat(commands, 2 * dev.N, axis=0), tape["ctrl"][:, :44]
    )
    audit = reconstruct(record, tape, eyes, dual=True)
    row = {
        "id": key,
        "sample": asdict(sample),
        "stop": p["outcome"],
        "start_ms": t["demo_pause"],
        "end_ms": t["end"],
        "steps": len(tape["ctrl"]),
        "frames": len(tape["rgb"]),
        "reference_sha256": digest,
        "prefix": prefix,
        "reconstructed": audit,
        "control_sha256": sha(tape["ctrl"]),
        "checks": p["pause"],
        "left_min_n": float(f[:, 5:].min()),
        "right_max_n": float(f[:, 1:3].max()),
        "other_n": float(f[:, [0, 3, 4]].max()),
        "peak_n": float(f.max()),
        "overlap_mm": pause["depth_mm"].max(0).tolist(),
        "unsupported_steps": int(
            np.sum(
                np.max(np.column_stack((f[:, 1:3].min(1), f[:, 5:].min(1))), axis=1)
                <= 0.02
            )
        ),
        "left_lost_steps": int(np.sum(f[:, 5:].min(1) <= 0.02)),
        "max_slot_error_mm": float(np.linalg.norm(displacement, axis=1).max()),
        "max_drift_mm": float(
            np.linalg.norm(displacement - displacement[0], axis=1).max()
        ),
        "speed_ratio": rate,
        "excess_rad": excess,
        "soft_errors": bad,
        "clips": clips["all"],
    }
    save(dest / key, record | {"pause": row}, tape)
    print(
        key,
        row["stop"],
        row["left_min_n"],
        row["max_drift_mm"],
        row["unsupported_steps"],
        flush=True,
    )
    return row


def check(rows, root):
    for case, r in zip(CASES, rows, strict=True):
        source = json.loads((root / f"follow_{case}.json").read_text())
        old = source["report"]
        assert r["id"] == case and r["sample"] == old["sample"]
        assert r["stop"] == old["policy"]["outcome"] and not old["score"]["passed"]
        assert (
            r["start_ms"] == old["times_ms"]["end"]
            and r["end_ms"] == r["start_ms"] + DURATION
        )
        assert (
            r["steps"] == r["end_ms"] * 8 and r["frames"] == old["score"]["frames"] + 8
        )
        assert r["prefix"]["ctrl"] == old["score"]["control_sha256"]
        assert (r["left_lost_steps"] == 0) == (r["left_min_n"] > 0.02)
        assert 0 <= r["unsupported_steps"] <= r["left_lost_steps"] <= DURATION * 8
        if r["right_max_n"] == 0:
            assert r["unsupported_steps"] == r["left_lost_steps"]
        assert r["peak_n"] >= max(r["left_min_n"], r["right_max_n"], r["other_n"])
        assert r["max_drift_mm"] <= 2 * r["max_slot_error_mm"]
        assert all(
            len(r["reconstructed"][field]) == 64
            for field in ("force", "rgb", "qpos", "depth_mm", "qvel")
        )
        for key in ("qpos", "rgb", "force", "depth_mm"):
            assert r["prefix"][key] == source["audit"]["reconstructed"][key]
        for offset, reading in zip(
            range(PERIOD, DURATION + 1, PERIOD), r["checks"], strict=True
        ):
            assert reading["ms"] == r["start_ms"] + offset
            first, last = reading["readings"]
            assert (
                first["ms"] == reading["ms"] - 120 and last["ms"] == reading["ms"] - 40
            )
            assert reading["width_ok"] == all(
                abs(f["gap_mm"] - DIAMETER) < 0.25 for f in (first, last)
            )
            assert reading["vision_ok"] == pair(
                first["reading"]["left"], last["reading"]["left"], "pinch"
            )
        print(
            case, r["stop"], r["left_min_n"], r["max_drift_mm"], r["unsupported_steps"]
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source", type=Path, default=OUT / title(False, True, False, "brake", True)
    )
    p.add_argument("--out", type=Path, default=OUT / "pause")
    p.add_argument("--report", type=Path)
    p.add_argument("--audits", type=Path, default=Path("reports/skills"))
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    root = args.report or args.out
    if args.check:
        check(json.loads((root / "pause.json").read_text()), args.audits)
        return
    rows = []
    samples = dict(conditions(FOLLOW_SEED, 2))
    eyes = BothEyes()
    try:
        for key in CASES:
            rows.append(experiment(key, samples[key], eyes, args.source, args.out))
    finally:
        eyes.close()
    root.mkdir(exist_ok=True, parents=True)
    (root / "pause.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
