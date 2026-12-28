"""Independent replay from recorded sensors, actuator-only simulation, and edge export."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import mujoco as mj
import numpy as np
from hand import ROOT
from pen_bench import CONDS, jobs, records, signed, table, weights
from pen_judge import EDGE, air_audit, digest, evaluate, joints
from pen_lab import BASE, U0, configure, plant
from pen_policy import ENC_TIMES, END, FRAME_TIMES, GATES
from pen_protocol import GROUPS, TEST, checksum, dump, protocol
from pen_runtime import replay


def full_replay(model, d, data):
    """Use the unpruned Wave 01 model, with all visual meshes and no auditing sensors."""
    x, z = data["start"], data["z"]
    configure(model, *z, d=d)
    mj.mj_resetData(model, d)
    d.qpos[:] = x[1:30]
    d.qvel[:] = x[30:58]
    if "approach" in data:
        d.ctrl[:] = U0
        mj.mj_step(model, d, nstep=len(data["approach"]))
    actual = np.empty_like(data["qpos"])
    actual[0] = d.qpos
    k = 0
    for u in data["commands"]:
        d.ctrl[:] = u
        for _ in range(2):
            mj.mj_step(model, d)
            k += 1
            actual[k] = d.qpos
    assert k == END and not any(w.number for w in d.warning)
    assert not np.any(d.qfrc_applied) and not np.any(d.xfrc_applied)
    return float(np.max(np.abs(actual - data["qpos"])))


def sample(net, file, record, m, d):
    with np.load(file, allow_pickle=False) as src:
        data = dict(src)
    assert np.allclose(data["z"], record["z"], rtol=0, atol=0)
    assert digest(data["rgb"][0]) == record["initial_frame"]
    cmd, prior, a = replay(net, data["rgb"], data["encoders"], record["memory_in"])
    assert np.array_equal(
        np.stack(list(a.rgb_points.values())), data["pixels"], equal_nan=True
    )
    assert np.array_equal(cmd, data["commands"])
    assert digest(cmd) == record["actions_sha256"] and prior == record["memory_out"]
    score = evaluate(data, data["z"])
    if "free" in data:
        score.update(air_audit(data, data["z"]))
    for k, val in score.items():
        assert val == record[k], (file, k, val, record[k])
    # With no usable visual history, memory must stay unchanged.
    for init in (None, 5.0):
        _, val, _ = replay(
            net,
            np.full_like(data["pixels"], np.nan),
            data["encoders"],
            init,
            extracted=True,
        )
        assert val == (init or 0.0)
    error = full_replay(m, d, data)
    assert error <= 1.0e-9, (file, error)
    return error


def verify(folder=TEST, model=EDGE, *, historical=False):
    manifest = folder / "protocol.json"
    cfg = json.loads(manifest.read_text())
    assert cfg == protocol(), "Unexpected or changed protocol"
    m = plant(full=True, audit=False)
    assert m.nsensor == 0 and not m.neq
    d = mj.MjData(m)
    common = dict(np.load(model, allow_pickle=False))
    summary = {
        "model": model.name,
        "sha256": checksum(model),
        "inputs": {},
        "full_replays": 0,
        "max_qpos_error": 0.0,
        "historical_source": historical,
        "raw_rgb_frames": 0,
    }
    original = table(records(folder, "adaptive"))
    first = {key[:3]: r["memory_out"] for key, r in original.items() if key[3] == 0}
    assert len(first) > 0
    for cond in CONDS:
        dst = folder / cond
        rows = records(folder, cond)
        if not rows:
            continue
        meta = json.loads((dst / "config.json").read_text())
        assert meta["model_sha256"] == checksum(model)
        assert meta["protocol_sha256"] == checksum(manifest)
        if not historical:
            for tag, name in [
                ("policy", "pen_policy"),
                ("vision", "spin_camera"),
                ("driver", "pen_judge"),
            ]:
                assert meta[tag + "_sha256"] == checksum(
                    ROOT / "scripts" / (name + ".py")
                )
        by_key = table(rows)
        assert len(rows) == len(by_key)
        net = weights(common, cond)
        count = 0
        for group in GROUPS:
            ordered = [r for r in rows if r["group"] == group]
            if not ordered:
                continue
            lines = (dst / (group + ".jsonl")).read_text().splitlines()
            assert ordered == [json.loads(v) for v in lines]
            with np.load(dst / (group + ".npz")) as inputs:
                px, en = inputs["pixels"], inputs["encoders"]
            assert px.shape == (len(ordered), len(FRAME_TIMES), 2, 2)
            assert en.shape == (len(ordered), len(ENC_TIMES), 22)
            idx = 0
            for case in cfg["cases"]:
                if case["group"] != group:
                    continue
                k = case["pair"]
                state = {}
                for sign, i, forced in jobs(case, cond, first):
                    row = ordered[idx]
                    assert row == by_key[group, k, sign, i]
                    assert row["z"] == signed(case, sign) and row["mode"] == cond
                    assert row["pre_ms"] == case["pre_ms"][i]
                    prior = forced if cond in ("reset", "swap") else state.get(sign)
                    assert row["memory_in"] == prior
                    cmd, updated, a = replay(
                        net, px[idx], en[idx], prior, extracted=True
                    )
                    assert (
                        digest(cmd) == row["actions_sha256"]
                        and updated == row["memory_out"]
                    )
                    assert a.held == row.get("held_policy", a.held)
                    state[sign] = updated
                    if sign == 1 and not row["pre_ms"]:
                        other = by_key[group, k, -1, i]
                        assert other["initial_frame"] == row["initial_frame"]
                        if not i or cond == "reset":
                            assert other["initial_command"] == row["initial_command"]
                    if cond == "adaptive" and k == 0:
                        f = dst / f"sample_{group}_{sign:+d}_{i}.npz"
                        err = sample(net, f, row, m, d)
                        summary["max_qpos_error"] = max(summary["max_qpos_error"], err)
                        summary["full_replays"] += 1
                        summary["raw_rgb_frames"] += len(FRAME_TIMES)
                    idx += 1
            assert idx == len(ordered)
            count += idx
        assert count == len(rows)
        summary["inputs"][cond] = count
        print(cond, count, flush=True)
    dump(folder / "verified.json", summary)
    print(json.dumps(summary, indent=2))
    return summary


def deploy(folder, model, target, *, repeats=12):
    target.mkdir(parents=True, exist_ok=True)
    for name in ("pen_policy.py", "pen_runtime.py", "spin_camera.py"):
        shutil.copyfile(ROOT / "scripts" / name, target / name)
    shutil.copyfile(model, target / "weights.npz")
    img, enc, reset, commands = [], [], [], []
    for group in ["opposite", "in_grip"]:
        for sign in [-1, 1]:
            for i in range(3):
                f = folder / "adaptive" / f"sample_{group}_{sign:+d}_{i}.npz"
                if not f.exists():
                    continue
                with np.load(f) as d:
                    img.append(d["rgb"])
                    enc.append(d["encoders"])
                    reset.append(i == 0)
                    commands.append(d["commands"])
    np.savez_compressed(target / "observations.npz", rgb=img, encoders=enc, reset=reset)
    np.savez_compressed(target / "reference.npz", commands=commands)
    dump(
        target / "interface.json",
        {
            "weights": checksum(model),
            "joint_names": joints(),
            "encoder_time_ms": ENC_TIMES.tolist(),
            "camera_time_ms": FRAME_TIMES.tolist(),
            "camera_latency_ms": 20,
            "policy_time_ms": GATES.tolist(),
            "output_period_ms": 2,
            "initial_frame": "available before release",
            "camera": "RGB uint8 480 x 360",
            "joint_units": "radians",
            "reinitialize": "Set prior=None at the start of each new object.",
        },
    )
    cmd = [sys.executable, "-B", "pen_runtime.py", "--repeats", str(repeats)]
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    env.pop("PYTHONPATH", None)
    report = json.loads(subprocess.check_output(cmd, cwd=target, env=env, text=True))
    assert report["no_dynamics_or_torch"]
    dump(target / "verified.json", report)
    with zipfile.ZipFile(
        BASE / (target.name + ".zip"), "w", zipfile.ZIP_DEFLATED
    ) as out:
        for f in sorted(target.iterdir()):
            if f.is_file() and f.suffix in (".py", ".npz", ".md", ".json"):
                out.write(f, target.name + "/" + f.name)
    print(target, report["timings"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=EDGE)
    ap.add_argument("--folder", type=Path, default=TEST)
    ap.add_argument(
        "--historical",
        action="store_true",
        help="Permit earlier policy and driver hashes when auditing archived results",
    )
    ap.add_argument("--deploy", type=Path)
    ap.add_argument("--repeats", type=int, default=12)
    opt = ap.parse_args()
    verify(opt.folder, opt.model, historical=opt.historical)
    if opt.deploy:
        deploy(opt.folder, opt.model, opt.deploy, repeats=opt.repeats)
