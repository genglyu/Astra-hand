"""Recover an offset coin on a tabletop with both head cameras looking away."""

import argparse

import numpy as np
from magic_coin import THICKNESS
from magic_model import OUT
from magic_record import archive
from magic_vision import palm_pose
from nail_coin_model import (
    DURATION,
    POS,
    ROT,
    SHIFT,
    TARGET,
    TIPS,
    O,
    initial,
    model,
    motion,
)
from nail_vision import LOOK, SCAN_MS, carry, locate, sweep
from scipy.spatial.transform import Rotation
from t800_trial import ArmUpdate, simulate
from wrist_drop import offscreen
from wrist_preflight import require_alignment
from wrist_sensor import LOW, RIG, P, Reader, spec

NAME = "nailpick"
TIMES = (720, 1180, 1250, 1850, 3100)


def analyze(m, r, hits, target=TARGET, origin=O, lead=0):
    n = round(0.001 / m.opt.timestep)
    q = r["qpos"]
    v = q[:, 58:61]
    xyz = (v - origin) * 1000.0
    normal = Rotation.from_quat(q[:, 61:], scalar_first=True).as_matrix()[:, :, 2]
    tilt = np.arccos(np.clip(normal[:, 2], -1.0, 1.0)) * 180.0 / np.pi
    lift = float((xyz[:, 2] - xyz[0, 2]).max())
    final = float(np.linalg.norm(v[-1, :2] - target[:2]) * 1e3)
    quiet = float(np.linalg.norm(v[-250 * n :] - v[-1], axis=1).max() * 1e3)
    rel = r["local"][:, 22:25]
    held = slice((lead + 880) * n, (lead + 2180) * n)
    pad = r["normal_n"][:, 0]
    both = float(np.mean((pad[held, 1:3] > 0.05).all(1)))
    drift = float(np.linalg.norm(rel[held] - rel[held.start], axis=1).max() * 1e3)
    force = float(pad.max())
    other = hits["table_hand_steps"] + hits["camera_steps"] + hits["other_coin_steps"]
    ok = bool(
        lift > 65.0
        and final < 1.5
        and both > 0.995
        and drift < 1.8
        and quiet < 0.12
        and tilt.max() < 3.0
        and abs(xyz[-1, 2] - THICKNESS / 2) < 0.07
        and force < 2.5
        and not other
        and (r["penetration_m"].max(0) * 1e3 < [0.05, 0.06, 0.05, 0.055]).all()
        and not r["contact"][-350 * n :].any()
    )
    return {
        "passed": ok,
        "lift_mm": lift,
        "translation_mm": float(np.linalg.norm(xyz[-1, :2] - xyz[0, :2])),
        "placement_error_mm": final,
        "final_height_mm": float(xyz[-1, 2]),
        "peak_tilt_deg": float(tilt.max()),
        "simultaneous_fraction": both,
        "peak_digit_n": force,
        "grip_drift_mm": drift,
        "settling_mm": quiet,
        "contacts": hits,
    }, {"table_mm": xyz, "tilt_deg": tilt}


def confirmation(images, readings, lead=0):
    keys = tuple(f"wrist_{lead + t}" for t in (720, 1180, 1250))
    fresh = all(
        not np.array_equal(images[a], images[b])
        for i, a in enumerate(keys)
        for b in keys[:i]
    )
    return fresh and all(readings[k]["accepted"] for k in keys[1:])


def perform(
    *,
    saved=None,
    register=True,
    watch=True,
    shift=SHIFT,
    spin=0.0,
    pad=0.43,
    approach=-0.215,
    grip=1.25,
    scan=False,
    view_shift_mm=(0.0, 0.0),
    correction=None,
    optics=None,
    **config,
):
    m = model(**config)
    if config.get("low"):
        if correction is not None or optics is not None:
            raise ValueError(
                "The original mount alignment fit does not apply to the low camera"
            )
        correction = np.r_[LOW - P, np.zeros(4)]
    n = round(0.001 / m.opt.timestep)
    lead = SCAN_MS if scan else 0
    # Shift only the observation pose(s), keeping both the table and the
    # inferred pickup point fixed in the world. The approach blends out
    # the offset before the fingers touch the coin.
    start = O + 0.001 * np.r_[view_shift_mm, 0.0]
    params = {"pad": pad, "z0": approach, "gap": grip, "scan": lead, "start": start}
    path, u, opened = motion(m, **params)
    d = initial(
        m, path, opened, shift=shift, spin=spin, height_mm=config.get("surface_mm", 0.0)
    )
    reader = (
        Reader(model(True, **config)) if (register or watch) and saved is None else None
    )
    if reader and optics is not None:
        optics(reader.m)
    photos = {}
    reads = {}
    reg = O
    target = TARGET
    samples = []

    def sample(q, t):
        nonlocal reg, target
        key = "wrist_" + str(t)
        rgb = reader.read(q) if reader else saved[key]
        photos[key] = rgb
        samples.append((rgb, palm_pose(m, q[:58])))
        if t != LOOK[-1]:
            return
        data = sweep(samples, O, correction=correction)
        reads["scan"] = {"ms": t, **data}
        if not data["accepted"]:
            raise ValueError("Unreliable scan. " + data["reason"])
        reg = np.array(data["surface_m"])
        target = TARGET + [0.0, 0.0, reg[2] - O[2]]
        plan, _, _ = motion(m, reg, target=target, **params)
        delay = 50
        # Tiny spline tails must never change any executed setpoint.
        np.testing.assert_allclose(
            path[:, : t + delay + 1], plan[:, : t + delay + 1], atol=0.003
        )
        plan[:, : t + delay + 1] = path[:, : t + delay + 1]
        return ArmUpdate(delay, plan)

    def read(q, t):
        key = "wrist_" + str(t + lead)
        rgb = reader.read(q) if reader else saved[key]
        photos[key] = rgb
        hand = palm_pose(m, q[:58])
        if t in (0, DURATION):
            result = locate(rgb, hand, O if t == 0 else target, correction=correction)
        else:
            guess = (
                hand[0] + hand[1] @ ROT.T @ ([0.0, 0.0, THICKNESS * 0.5] - POS) * 0.001
            )
            desk = reg + [0.0, 0.0, THICKNESS * 0.0005]
            result = carry(rgb, hand, desk, guess, correction=correction)
        reads[key] = dict(ms=t + lead, **result)
        if t == 1250 and not confirmation(photos, reads, lead):
            raise ValueError("No fresh lift confirmation. Sideways motion withheld.")
        if t == 1850 and not result["accepted"]:
            raise ValueError("Coin missing during transit. Descent withheld.")

    hits = {"table_hand_steps": 0, "camera_steps": 0, "other_coin_steps": 0}
    surface = m.geom("surface").id
    coin = m.geom("token").id
    rig = m.body(RIG).id
    nails = {m.geom(k).id for k in TIPS} if config.get("nail", True) else set()

    def monitor(i, g):
        for c in g.contact:
            a, b = c.geom
            if a == coin or b == coin:
                other = b if a == coin else a
                if other != surface and other not in nails:
                    hits["other_coin_steps"] += 1
            elif a == surface or b == surface:
                hits["table_hand_steps"] += 1
            if m.geom_bodyid[a] == rig or m.geom_bodyid[b] == rig:
                hits["camera_steps"] += 1

    try:
        if register and not scan:
            read(d.qpos, 0)
            initial_view = reads["wrist_0"]
            if not initial_view["accepted"]:
                raise ValueError("Unreliable table registration. Do not approach.")
            reg = np.array(initial_view["surface_m"])
            path, u, _ = motion(m, reg, **params)
            np.testing.assert_array_equal(path[0, 0, :34], d.qpos[:34])
        gate = (
            {n * (t + lead): lambda q, t=t: read(q, t) for t in TIMES[:-1]}
            if watch
            else {}
        )
        if register and scan:
            gate.update({n * t: lambda q, t=t: sample(q, t) for t in LOOK})
        trial = simulate(
            m, ("token",), None, u, path, state=d, guard=gate, monitor=monitor
        )
        if watch:
            read(trial["qpos"][-1], DURATION)
    finally:
        if reader:
            reader.close()

    table = O + [0.0, 0.0, config.get("surface_mm", 0.0) * 0.001]
    info, data = analyze(m, trial, hits, origin=table, lead=lead)
    # True position is used only once the full command tape is finished.
    e = float(np.linalg.norm((reg - trial["qpos"][0, 58:61])[:2]) * 1e3)
    info.update(
        registration_mm=e,
        observations=reads,
        shift_mm=np.asarray(shift).tolist(),
        wrist=spec(m),
    )
    if scan or config.get("surface_mm", 0.0):
        info.update(
            height_error_mm=float((reg[2] - table[2]) * 1e3),
            surface_mm=config.get("surface_mm", 0.0),
        )
    if watch:
        last = reads["wrist_" + str(DURATION + lead)]
        head = offscreen(m, trial["qpos"], range(DURATION + lead + 1))
        info["head_audit"] = head
        if last["accepted"]:
            err = np.subtract(last["surface_m"], trial["qpos"][-1, 58:61])[:2]
            info["last_visual_error_mm"] = float(np.linalg.norm(err) * 1e3)
        info["passed"] &= bool(
            head["outside_both"] == head["checked_ms"]
            and last["accepted"]
            and info["last_visual_error_mm"] < 0.5
            and e < 0.5
        )
    return m, trial, info, data | photos


def record(*, check=False, saved=False):
    require_alignment(fresh=not (saved or check), nails=True)
    src = np.load(OUT / (NAME + ".npz")) if check or saved else None
    try:
        m, trial, info, extra = perform(saved=src)
    finally:
        if src is not None:
            src.close()
    bare = model(nail=False)
    info["added_nail_mass_g"] = float((m.body_mass.sum() - bare.body_mass.sum()) * 1e3)
    info["nominal_extension_mm"] = 1.6
    print(info, flush=True)
    return archive(NAME, model(True), trial, info, extra, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--saved", action="store_true")
    record(**vars(p.parse_args()))
