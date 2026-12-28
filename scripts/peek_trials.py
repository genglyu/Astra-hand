"""Matched hand movements with and without a two-joint visual check."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from magic_model import OUT
from magic_record import physical
from palm_trials import cases
from wrist_coin import locate, phase
from wrist_peek import BEFORE, CONFIRM, LEAD, NAME, PHOTOS, START, fresh, perform

PATH = OUT / "peek_trials.json"
POLICIES = {"keep": (False, False), "peek": (True, False), "level": (True, True)}


def conditions():
    return [(key, opts) for key, opts in cases() if key != "missing"]


def jobs():
    for name, options in conditions():
        for policy in POLICIES:
            yield name, options, policy
    yield "loss", {}, "peek"
    yield "last", {}, "peek"


def masks(name):
    if name == "loss":
        return START + CONFIRM
    if name == "last":
        return CONFIRM[-1:]
    return ()


def entry(name, policy):
    return policy + "_" + name


def settings(key):
    if key in ("advance_low", "advance_low_hold"):
        return key == "advance_low", False
    if key in ("advance", "advance_hold"):
        return key == "advance", False
    return POLICIES[key]


def trial(job, *, compare_arm=False):
    name, opts, key = job
    active, level = settings(key)
    low = key.startswith("advance_low")
    row = {"name": name, "options": opts, "policy": key}
    try:
        m, r, info, signals = perform(
            active=active,
            level=level,
            follow=key.startswith("advance"),
            low=low,
            mask=masks(name),
            inspect=False,
            **opts,
        )
    except ValueError as e:
        if "No reliable pinch" not in str(e):
            raise
        row["status"] = "no release"
        return row, None
    check = physical(m, r)
    dt = m.opt.timestep
    step = round(0.001 / dt)
    i = (START[-1] + LEAD) * step
    a, b = CONFIRM
    frac = r["local"][[a * step, b * step], 22:25] * 1000.0
    images = np.stack([signals[f"wrist_{t}"] for t in PHOTOS])
    work = abs(r["torque_nm"][:, 34:56] * r["qvel"][:, 34:56])
    action = info["decision"]
    row.update(
        status="opened" if action["open_ms"] is not None else "withheld",
        decision=action,
        stable=info["settled_at_check"],
        success=bool(info["passed"] and check["actuator_checks"]),
        camera_touches=info["rig_contact_steps"],
        actuator_checks=check["actuator_checks"],
        audit_mm=frac.tolist(),
        center_mm=info["center_mm"],
        error_mm=info["during_peek_mm"],
        hand_abs_work_j=float(work.sum() * dt),
        verify_work_j=float(work[i : 3420 * step].sum() * dt),
        mcp_deg=np.degrees(
            r["local"][b * step, [9, 13]] - r["local"][i, [9, 13]]
        ).tolist(),
        prefix_hash=hashlib.sha256(r["qpos"][: i + 1].tobytes()).hexdigest(),
        state_sha256=check["state_sha256"],
    )
    if compare_arm:
        arm = abs(r["torque_nm"][:, 27:34] * r["qvel"][:, 27:34])
        row["arm_abs_work_j"] = float(arm.sum() * dt)
        row["pre_motion_hash"] = hashlib.sha256(
            r["qpos"][: 1316 * step].tobytes()
        ).hexdigest()
    if low:
        row["camera_poses"] = r["qpos"][np.array(PHOTOS) * step].tolist()
    print(name, key, row["status"], row["stable"], row["success"], flush=True)
    return row, images


def verify(f, im):
    from wrist_sensor import LOW, P

    if "decision" not in f:
        assert f["status"] == "no release"
        return
    observations = {}

    def pair(ts, target):
        a, b = ts
        return fresh(frames[a], frames[b], observations[a], observations[b], target)

    frames = dict(zip(PHOTOS, im[entry(f["name"], f["policy"])], strict=True))
    for t, rgb in frames.items():
        ev = locate(
            rgb if t not in masks(f["name"]) else np.zeros_like(rgb),
            origin=LOW if f["policy"].startswith("advance_low") else P,
        )
        observations[t] = {"phase": phase(ev), **ev}
    assert pair(BEFORE, "pinch")
    early = pair(START, "palm")
    late = pair(CONFIRM, "palm")
    assert early == f["decision"]["initial_pair"]
    assert late == f["decision"]["second_pair"] == (f["status"] == "opened")
    assert (f["decision"]["peek_ms"] is not None) == (
        not early and settings(f["policy"])[0]
    )
    assert not fresh(
        frames[CONFIRM[0]],
        frames[CONFIRM[0]],
        observations[CONFIRM[0]],
        observations[CONFIRM[0]],
        "palm",
    )


def totals(cases, policies=POLICIES):
    counts = {}
    for key in policies:
        rows = [r for r in cases if r["policy"] == key]
        go = [r for r in rows if r["status"] == "opened"]
        responded = [r for r in rows if "decision" in r]
        counts[key] = {
            "trials": len(rows),
            "released": len(responded),
            "peek": sum(r["decision"]["peek_ms"] is not None for r in responded),
            "opened": len(go),
            "unstable_open": sum(not r["stable"] for r in go),
            "stable_withheld": sum(
                r["stable"] and r["status"] == "withheld" for r in responded
            ),
            "unstable_withheld": sum(
                not r["stable"] and r["status"] == "withheld" for r in responded
            ),
            "rig_contact": sum(r["camera_touches"] > 0 for r in responded),
            "complete": sum(r["success"] for r in go),
            "mean_verify_mj": float(
                np.mean([r["verify_work_j"] for r in responded]) * 1000.0
            ),
        }
    return counts


def check(path=PATH, *, images=True):
    data = json.loads(path.read_text())
    rows = data["trials"]
    assert list(jobs()) == [(r["name"], r["options"], r["policy"]) for r in rows]
    assert totals(rows[:-2]) == data["counts"]
    assert all(x["status"] == "withheld" and x["stable"] for x in rows[-2:])
    assert (
        rows[1]["state_sha256"]
        == json.loads((OUT / (NAME + ".json")).read_text())["state_sha256"]
    )
    for i in range(0, len(rows) - 2, 3):
        assert rows[i].get("prefix_hash") == rows[i + 1].get("prefix_hash")
    if images:
        with np.load(path.with_suffix(".npz")) as src:
            for row in rows:
                verify(row, src)
    print(data["counts"], flush=True)


def run(workers):
    rows = []
    raw = {}
    with ProcessPoolExecutor(workers) as pool:
        for row, photos in pool.map(trial, jobs()):
            rows.append(row)
            if photos is not None:
                raw[entry(row["name"], row["policy"])] = photos
    np.savez_compressed(PATH.with_suffix(".npz"), **raw)
    PATH.write_text(
        json.dumps(
            {"origin": "simulation", "counts": totals(rows[:-2]), "trials": rows},
            allow_nan=False,
            indent=2,
        )
        + "\n"
    )
    check()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        check()
    else:
        run(args.workers)
