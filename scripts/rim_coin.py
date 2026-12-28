"""Bare thumb slides a flat coin, lifts away to look, then pinches with index."""

import argparse

import numpy as np
from magic_model import OUT
from magic_record import archive
from magic_vision import palm_pose
from nail_vision import locate
from rim_coin_model import (
    BEGIN,
    DURATION,
    EDGE,
    LAND,
    SHIFT,
    SIDE,
    W,
    action,
    initial,
    model,
    path,
    refine,
)
from scipy.spatial.transform import Rotation
from t800_trial import ArmUpdate, simulate
from wrist_drop import offscreen
from wrist_preflight import require_alignment
from wrist_sensor import LOW, RIG, P, Reader, spec

NAME = "edgepick"
PEEK = (1510, 1550)
READ = (480, 910, *PEEK, 2190, 3100, 4500)
DELAY = 140


def pose(rgb, palm, before=False, *, low=False):
    guess = EDGE + W[:, 0] * (BEGIN if before else 3.0) * 0.001
    obs = locate(
        rgb,
        palm,
        guess,
        minimum=650,
        correction=np.r_[LOW - P, np.zeros(4)] if low else None,
    )
    if obs["accepted"]:
        point = np.array(obs["surface_m"])
        obs["edge_xy_mm"] = ((point - EDGE) @ W * 1e3)[:2].tolist()
    return obs


def estimate(observations):
    if len(observations) != 2 or not all(o["accepted"] for o in observations):
        return None
    xy = np.array([o["edge_xy_mm"] for o in observations])
    if np.linalg.norm(xy[1] - xy[0]) > 0.6:
        return None
    avg = xy.mean(0)
    if not (1.3 < avg[0] < 4.9 and abs(avg[1]) < 5.0):
        return None
    return avg


def assess(m, r, bad):
    n = round(0.001 / m.opt.timestep)
    q = r["qpos"]
    xyz = (q[:, 58:61] - EDGE) @ W * 1e3
    tilt = np.degrees(
        np.arccos(
            np.clip(
                Rotation.from_quat(q[:, 61:], scalar_first=True).as_matrix()[:, 2, 2],
                -1.0,
                1.0,
            )
        )
    )
    held = slice(2670 * n, 4190 * n)
    slide = slice(900 * n, 1180 * n)
    gap = slice(1510 * n, 2100 * n)
    f = r["normal_n"][:, 0]
    grip = float((f[held, 1:3].min(1) > 0.02).mean())
    drag = float((f[slide, 1] > 0.04).mean())
    shift = float(xyz[0, 0] - xyz[1550 * n, 0])
    loose = bool(not r["contact"][gap].any())
    moved = float(xyz[:, 2].max() - xyz[0, 2])
    settled = float(np.linalg.norm(xyz[-240 * n :] - xyz[-1], axis=1).max())
    error = float(np.linalg.norm(xyz[-1, :2] - [LAND, SIDE]))
    active = f[: 1510 * n, 2:].max()
    extra = f[:, [0, 3, 4, 5]].max()
    overlaps = r["penetration_m"].max(0) * 1e3
    ok = bool(
        moved > 51.0
        and grip > 0.995
        and drag > 0.86
        and loose
        and 14.0 < shift < 20.0
        and not r["contact"][-200 * n :].any()
        and 1.0 < xyz[1550 * n, 0] < 5.5
        and extra < 1e-6
        and active < 1e-6
        and f.max() < 2.75
        and tilt.max() < 4.0
        and abs(xyz[-1, 2] - 1.05) < 0.08
        and settled < 0.14
        and error < 1.5
        and np.all(overlaps < [0.05, 0.16, 0.05, 0.13])
        and not any(bad.values())
    )
    return {
        "passed": ok,
        "slide_mm": shift,
        "starting_distance_mm": float(xyz[0, 0]),
        "after_slide_mm": xyz[1550 * n, :2].tolist(),
        "final_position_mm": xyz[-1].tolist(),
        "initial_overhang_mm": max(0.0, 14.0 - float(xyz[0, 0])),
        "overhang_after_slide_mm": 14.0 - float(xyz[1550 * n, 0]),
        "lift_mm": moved,
        "peak_tilt_deg": float(tilt.max()),
        "peak_digit_n": float(f.max()),
        "thumb_slide_duty": drag,
        "regrasp_duty": grip,
        "free_between": loose,
        "peak_other_n": float(max(active, extra)),
        "settling_mm": settled,
        "placement_error_mm": error,
        "contacts": bad,
    }, {"table_mm": xyz, "tilt_deg": tilt}


def perform(
    *,
    saved=None,
    look=True,
    offset=(0.0, 0.0),
    spin=0.0,
    peek=6.0,
    force=0.81,
    slide_gain=0.0,
    sparse=False,
    **cfg,
):
    m = model(**cfg)
    n = round(0.001 / m.opt.timestep)
    base = path(m)
    u, h = action(m, peek=peek, force=force)
    d = initial(m, base, h, offset, spin)
    reader = Reader(model(True, **cfg)) if look and saved is None else None
    photos = {}
    reads = {}
    decision = {}
    rig = m.body(RIG).id
    table = m.geom("surface").id
    coin = m.geom("token").id
    bad = {"table_hand_steps": 0, "rig_steps": 0, "other_coin_steps": 0}
    pads = set()
    for word in ("thumb", "index"):
        k = m.body("right_" + word + "_DP").id
        candidates = [
            g
            for g in np.flatnonzero(m.geom_bodyid == k)
            if m.geom_contype[g] and m.geom(g).name.startswith("piece_")
        ]
        pads.add(candidates[-1])

    def guard(q, t):
        nonlocal base
        key = "wrist_" + str(t)
        img = reader.read(q) if reader else saved[key]
        photos[key] = img
        palm = palm_pose(m, q[:58])
        reads[t] = {"ms": t, **pose(img, palm, t < 1000, low=cfg.get("low", False))}
        if t == 480 and (
            not reads[t]["accepted"]
            or np.linalg.norm(np.array(reads[t]["edge_xy_mm"]) - [BEGIN, 0.0]) > 5.0
        ):
            raise ValueError("Unreliable initial view. Withhold thumb press.")
        if t == 480 and slide_gain:
            # Only the edge-normal displacement matters to the push. Limit
            # the correction as the near-grazing image has depth uncertainty.
            dx = reads[t]["edge_xy_mm"][0] - BEGIN
            delta = float(np.clip(slide_gain * dx, -1.25, 1.25))
            plan = path(m, slide=SHIFT + delta)
            begin = t + DELAY
            np.testing.assert_allclose(
                base[:, : begin + 1], plan[:, : begin + 1], atol=1e-6
            )
            plan[:, : begin + 1] = base[:, : begin + 1]
            base = plan
            decision.update(slide_change_mm=delta, slide_earliest_ms=begin)
            return ArmUpdate(DELAY, plan)
        if t == PEEK[-1]:
            avg = estimate([reads[s] for s in PEEK])
            if avg is None or np.array_equal(photos["wrist_" + str(PEEK[0])], img):
                raise ValueError("Unreliable overhang. Withhold the pinch.")
            decision.update(pinch_xy_mm=avg.tolist(), earliest_ms=t + DELAY)
            return ArmUpdate(DELAY, refine(m, base, avg))

    def monitor(i, d):
        for c in d.contact:
            a, b = c.geom
            if coin in (a, b):
                k = b if a == coin else a
                if k not in pads and k != table:
                    bad["other_coin_steps"] += 1
            elif table in (a, b):
                bad["table_hand_steps"] += 1
            if rig in (m.geom_bodyid[a], m.geom_bodyid[b]):
                bad["rig_steps"] += 1

    try:
        stamps = (480, *PEEK) if sparse else READ
        gate = {n * t: lambda q, t=t: guard(q, t) for t in stamps} if look else {}
        r = simulate(m, ("token",), None, u, base, state=d, guard=gate, monitor=monitor)
    finally:
        if reader:
            reader.close()
    info, data = assess(m, r, bad)
    head = offscreen(m, r["qpos"], range(DURATION + 1))
    info["passed"] &= head["outside_both"] == head["checked_ms"]
    # Evaluate the final estimate only after all commands are finished.
    if look:
        e = np.subtract(decision["pinch_xy_mm"], info["after_slide_mm"])
        decision["audit_error_mm"] = float(np.linalg.norm(e))
        info["passed"] &= decision["audit_error_mm"] < 0.9
    info.update(
        observations=list(reads.values()),
        decision=decision,
        head_audit=head,
        wrist=spec(m),
        peek_mm=peek,
    )
    return m, r, info, data | photos


def record(*, check=False, saved=False):
    require_alignment(fresh=not (saved or check))
    src = np.load(OUT / (NAME + ".npz")) if check or saved else None
    try:
        _, trial, info, extra = perform(saved=src)
    finally:
        if src is not None:
            src.close()
    print(info, flush=True)
    return archive(NAME, model(True), trial, info, extra, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--saved", action="store_true")
    p.add_argument("--check", action="store_true")
    record(**vars(p.parse_args()))
