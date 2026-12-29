"""Offline Weftlark 0.2 Authoring 1 receipt and Transition 1 negative control."""

import csv
import io
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from thumb_margin_fit import train
from thumb_reseat_data import motion
from thumb_trials import template

HERE = Path(__file__).resolve().parent
FRAMEWORK = HERE.parents[1] / "weftlark"
BIN = FRAMEWORK / "target/release"
sys.path.insert(0, str(FRAMEWORK))
from weftlark import authoring, deliver, transition
from weftlark.learning import History, identity
from weftlark.lock import Archive, Refusal, canonical, digest, parse


def contract():
    plant = template()
    axes = []
    for j, initial in enumerate(motion(0, 0)[0]):
        lo, hi = np.rint(plant.jnt_range[j] * 1e6).astype(int)
        axes.append(
            {
                "name": plant.joint(j).name,
                "unit": "urad",
                "min": int(lo),
                "max": int(hi),
                "initial": round(initial * 1e6),
                "max_step": 446397,
            }
        )
    return {
        "v": "0.2",
        "op": "configure",
        "resource": "right.hand",
        "profile": "joint.v1",
        "mode": "position",
        "clock": "episode",
        "epoch": 1,
        "floor": 0,
        "frame": "palm",
        "skill": "thumb.spin",
        "revision": "1",
        "criterion": "spin.4",
        "context": "simulation",
        "tick_ns": "1000000",
        "ttl_ns": "3000000",
        "axes": axes,
        "inputs": [{"name": a["name"], "unit": "urad"} for a in axes]
        + [{"name": "thumb.force", "unit": "mN"}],
    }


def submit(data, lab):
    config = contract()
    h = History(
        Archive(lab / "objects"),
        BIN / "weftlark-learn",
        subject="wave.01.right",
        world="simulation",
        domain=b"fixed wrist. support. shadow monitor only. 1 or 0.5 ms",
    )
    skill = io.BytesIO()
    np.save(skill, motion(0, 0))
    base = h.archive.publish(
        config,
        {
            "skill": skill.getvalue(),
            "monitor": (HERE / "thumb_margin.py").read_bytes(),
            "verifier": (HERE / "thumb_trials.py").read_bytes(),
            "memory": None,
            "planner": None,
            "model": None,
            "arbiter": None,
        },
    )
    parent = h.append(
        h.packet(
            "seed",
            base,
            previous=None,
            actor="hand.lab",
            reason=b"Frozen command baseline without risk prediction",
        )
    )
    # Bind only the offline protocol counterexample. This is never a write grant.
    env = {
        "runtime": b"weftlark 0.2 cdb6511 / 3a2cad0 transition checker",
        "adapter": Path(__file__).read_bytes(),
        "transport": b"local stdin, no device",
        "plant": b"no physics in this negative protocol fixture",
        "calibration": b"unknown recovery, no device evidence",
        "scenario": b"offline.limit: loose thumb support, no certified fallback at 109 ms",
    }
    pin = h.archive.prepare(base, config, env, world="simulation", run="offline.limit")
    room = lab / "practice"
    public = {"robot_config/contract.json": canonical(config)}
    for name in ("train_1", "train_2", "cal_1", "cal_2"):
        public[f"perception/{name}.npz"] = (data / f"{name}.npz").read_bytes()
        with (data / f"{name}.csv").open() as f:
            fields = ["seed", "urad", "passed"]
            stream = io.StringIO()
            out = csv.DictWriter(
                stream, fields, extrasaction="ignore", lineterminator="\n"
            )
            out.writeheader()
            out.writerows(csv.DictReader(f))
            public[f"perception/{name}.csv"] = stream.getvalue().encode()
    offer = authoring.export(
        h,
        room,
        parent=parent,
        part="model",
        format="margin.npz.v1",
        inputs=public,
        brief=b"Offline fixed-wrist monitoring only. Fit the discrete tolerance of the fixed strike at 109 ms. Use local prefixes and optionally one 90 ms RGB feature vector. No runtime authority or task acceptance. Assess separately by solver step.",
    )
    # Only practice prefixes and practice labels are visible through this data interface.
    with (room / "skills/candidate").open("wb") as f:
        np.savez_compressed(f, **train(room / "perception"))
    (room / "tools/fit.py").write_bytes((HERE / "thumb_margin_fit.py").read_bytes())
    (room / "tools/thumb_margin.py").write_bytes(
        (HERE / "thumb_margin.py").read_bytes()
    )
    (room / "knowledge/limits.txt").write_bytes(
        b"Discrete probes only. No continuous bound. No recovery proof. No automatic rollout."
    )
    message = deliver.pack(
        room, tools=("fit.py", "thumb_margin.py"), knowledge=("limits.txt",)
    )
    receipt = authoring.receive(
        h,
        BIN / "weftlark-author",
        active_offer=offer,
        message=message,
        max_bytes=200000,
        producer="hand.practice",
    )
    p = h.get(h.get(receipt)["proposal"])
    payload = h.archive.read(p["payload"])
    assert payload == (data / "policy.npz").read_bytes()
    broken = parse(message)
    broken["blobs"].pop(0)
    try:
        authoring.receive(
            h,
            BIN / "weftlark-author",
            active_offer=offer,
            message=canonical(broken),
            max_bytes=200000,
            producer="hand.practice",
        )
    except Refusal as exc:
        assert str(exc) == "artifact_mismatch"
    else:
        raise AssertionError("missing artifact accepted")
    assert len(h.history()) == 1 and identity(h.history()[0]) == parent
    return {
        "offer": h.get(offer),
        "proposal": p,
        "receipt": h.get(receipt),
        "receipt_id": receipt,
        "selected": parent,
        "base": base,
        "pin": pin,
        "missing": "artifact_mismatch",
        "contract": identity(h.get(base)["contract"]),
    }


def check_recovery(report):
    # Counterfactual consultation test only. No recovery for a loose pen has been certified.
    intent = {
        "transition": "1",
        "pin": report["pin"],
        "contract": report["contract"],
        "generation": 1,
        "run": "offline.limit",
        "resource": "right.hand",
        "clock": "episode",
        "task": "spin",
        "goal": "turn",
        "consult": "review",
        "source": "support",
        "target": "strike",
        "opened_ns": "109000000",
        "until_ns": "120000000",
        "limit_ns": "1149000000",
        "deadline_ns": "1150000000",
        "tick_ns": "1000000",
        "ttl_ns": "3000000",
        "review_ns": "1000000",
        "transfer_ns": "10000000",
        "recovery_ns": "500000000",
    }
    uid = identity(intent)
    frame = {
        "sample": 110,
        "sampled_ns": "109000000",
        "error_ns": "0",
        "clear": True,
        "evidence": digest(b"No demonstrated recovery"),
        "maintain": "unknown",
        "entry": "unknown",
        "path": "unknown",
        "release": "unknown",
        "recovery": "unknown",
    }
    check = {
        "now_ns": "109000000",
        "phase": "running",
        "current": uid,
        "frame": frame,
        "reply": None,
    }
    packet = {"intent": intent, "checks": [check]}
    message = canonical(packet)
    result = transition.check(message)
    rust = subprocess.run(
        [BIN / "weftlark-transition"],
        input=message + b"\n",
        capture_output=True,
        check=True,
        timeout=10,
    )
    assert (
        result
        == parse(rust.stdout)
        == {"error": None, "decisions": [{"state": "protect", "reason": "no_recovery"}]}
    ), (result, rust.stdout)
    return {"trace": packet, "result": result}


if __name__ == "__main__":
    data = Path(sys.argv[1])
    lab = Path(tempfile.mkdtemp(dir=data, prefix="authoring."))
    report = submit(data, lab)
    report["recovery_check"] = check_recovery(report)
    (data / "receipt.json").write_bytes(canonical(report) + b"\n")
    print(lab, report["receipt_id"])
