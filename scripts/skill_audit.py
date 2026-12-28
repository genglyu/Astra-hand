"""Reconstruct contacts and RGB, then inject sensor faults at decision boundaries."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import mujoco as mj
import numpy as np
from skill_drive import Eyes, Trace
from skill_entry import decide, run, save, sha, verify
from skill_world import OUT, Sample, build, initial


def reconstruct(report, tape, eyes, *, dual=False):
    """Recompute every contact through mj_contactForce, independent of the logger.

    The only initial values read from the trajectory are the robot's angles.
    The object's initial state is rebuilt from the trial specification.
    """
    sample = Sample(**report["sample"])
    m = build(sample, dual=dual)
    d = initial(m, sample, tape["qpos"][0, : m.nu])
    assert tape["dt"] == m.opt.timestep
    n = round(0.001 / tape["dt"])
    classes = Trace(m, sample, middle=dual or report["policy"]["mode"] == "push").lookup
    check = {key: np.empty_like(tape[key]) for key in ("qpos", "qvel", "rgb")}
    for key in ("force", "depth_mm"):
        check[key] = np.zeros_like(tape[key])
    frames = {int(t) * n: j for j, t in enumerate(tape["camera_ms"])}
    assert len(frames) == len(tape["rgb"])
    rng = np.random.default_rng(sample.seed)
    aux = np.random.default_rng([sample.seed, 211])
    times = report["times_ms"]
    probe = times.get("probe")
    probe_end = times.get("drag", times.get("brake"))
    wrench = np.empty(6)
    for k, u in enumerate(tape["ctrl"]):
        check["qpos"][k] = d.qpos
        if k in frames:
            if dual:
                if "return" in report["policy"]:
                    eyes.both = k >= times.get("ret_wait", times["end"]) * n
                eyes.wrist = (
                    k
                    >= times.get("precheck", times.get("align_left", times["end"])) * n
                )
            rgb = eyes.read(sample, d.qpos)
            if sample.rgb_sigma:
                camera = (
                    aux if probe is not None and probe * n <= k < probe_end * n else rng
                )
                noise = camera.normal(0.0, sample.rgb_sigma, rgb.shape)
                rgb = np.clip(np.rint(rgb + noise), 0, 255).astype(np.uint8)
            check["rgb"][frames[k]] = rgb
        d.ctrl[:] = u
        mj.mj_step(m, d)
        check["qvel"][k] = d.qvel[: m.nu]
        for j, c in enumerate(d.contact):
            kind = classes[c.geom1, c.geom2]
            mj.mj_contactForce(m, d, j, wrench)
            check["force"][k, kind] += wrench[0]
            check["depth_mm"][k, kind] = max(check["depth_mm"][k, kind], -1e3 * c.dist)
    check["qpos"][-1] = d.qpos
    for key, value in check.items():
        np.testing.assert_array_equal(tape[key], value, err_msg=key)
    return {key: sha(value) for key, value in check.items()}


FAULTS = {
    "lost_survey": ("seek", "no_desk"),
    "lost_edge": ("turn", "no_clean_edge"),
    "stale_open_fingers": ("pinch", "encoder_gap"),
    "lost_proof": ("proof", "no_visible_proof"),
    "frozen_edge": ("proof", "failed_proof"),
}


def negatives(mode, q, n, ms, rgb, times):
    """A single observation is changed, without reusing data after a decision diverges."""
    outcomes = {}
    for name, (stage, expected) in FAULTS.items():
        applied = None

        def fault(label, reply, stage=stage, name=name):
            nonlocal applied
            assert applied is None, "policy issued motion after the fault"
            if label != stage:
                return reply
            applied = reply.tick
            if name == "stale_open_fingers":
                return replace(reply, q=q[(times["pinch"] + 620) * n].copy())
            frames = list(reply.frames)
            if name == "frozen_edge":
                src = rgb[ms.tolist().index(times["pinch"] - 40)]
                frames = [replace(frame, rgb=src) for frame in frames]
            else:
                frames[-1] = replace(frames[-1], rgb=np.zeros_like(frames[-1].rgb))
            return replace(reply, frames=tuple(frames))

        policy, stamps, _ = decide(mode, q, n, ms, rgb, fault)
        assert applied == stamps["end"] and policy.log["outcome"] == expected, (
            name,
            policy.log["outcome"],
        )
        outcomes[name] = {
            "stage": stage,
            "ms": applied,
            "outcome": policy.log["outcome"],
        }
    return outcomes


def audit(path, eyes):
    report = json.loads(path.with_suffix(".json").read_text())
    with np.load(path.with_suffix(".npz")) as src:
        tape = dict(src)
    verify(report, tape)
    hashes = reconstruct(report, tape, eyes)
    faults = {}
    if report["policy"]["outcome"] == "confirmed":
        faults = negatives(
            report["policy"]["mode"],
            tape["qpos"][:, :58].copy(),
            round(0.001 / tape["dt"]),
            tape["camera_ms"],
            tape["rgb"],
            report["times_ms"],
        )
    return {
        "id": path.name,
        "steps": len(tape["ctrl"]),
        "frames": len(tape["rgb"]),
        "sha256": hashes
        | {"ctrl": sha(tape["ctrl"]), "reference": report["reference_sha256"]},
        "faults": faults,
    }


def recovery(source, eyes, check):
    """Same long slide from the development set for both recordings."""
    from skill_trials import cases

    key = "slippery_coin_01"
    sample = dict(cases())[key]
    result = {"case": key}
    for mode in ("guard", "push"):
        path = source / mode
        if not check:
            report, tape = run(sample, eyes, mode=mode)
            save(path, report, tape)
            del tape
        report = json.loads(path.with_suffix(".json").read_text())
        assert Sample(**report["sample"]) == sample and report["policy"]["mode"] == mode
        verified = audit(path, eyes)
        result[mode] = {"report": report, "audit": verified}
        print(
            mode,
            verified["steps"],
            "steps reproduced",
            report["score"]["failures"],
            flush=True,
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source_type = parser.add_mutually_exclusive_group()
    source_type.add_argument("--demo", action="store_true")
    source_type.add_argument("--recovery", action="store_true")
    parser.add_argument(
        "--check", action="store_true", help="reuse existing recovery tapes"
    )
    parser.add_argument("--source", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    source = args.source or OUT / (
        "comparison" if args.recovery else "demo" if args.demo else "validation"
    )
    output = args.out or (source if args.recovery else OUT) / "audit.json"
    eyes = Eyes()
    results = []
    try:
        if args.recovery:
            results = recovery(source, eyes, args.check)
        else:
            for k in ("card", "coin"):
                result = audit(
                    source / (k if args.demo else f"random_{k}_00_predict"), eyes
                )
                results.append(result)
                print(
                    result["id"],
                    result["steps"],
                    result["frames"],
                    len(result["faults"]),
                    "passed",
                    flush=True,
                )
    finally:
        eyes.close()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
