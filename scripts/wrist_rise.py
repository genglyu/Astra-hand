"""Rise and reinsert an elastic card with a wrist RGB view and no head feedback."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import mujoco as mj
import numpy as np
from magic_feedback import MUS
from magic_model import OUT
from magic_record import archive, physical
from magic_rise import DT, LOAD, OFFSET, analyze, reference
from magic_rise_model import DEFAULT, build
from magic_rise_plan import commands, position, setup
from t800_plan import smooth
from t800_trial import simulate
from wrist_case import plateau, read
from wrist_preflight import require_alignment
from wrist_sensor import LOW, RIG, P, Reader, spec

NAME = "wristrise"
LOOK = (2170, 2250)
BEGIN = 2460
RETURN = 3290
BASE = 36.70
SHOW = (500, 1320, *LOOK, 3010, 3180, 3550, 4240)


def correction(h):
    # Fit to one deck and one script. A short stroke suggests drag or
    # compliance, not a unique value of Coulomb friction.
    return float(np.clip((BASE - h) * 1.60, 0.0, 3.6)), float(
        np.clip((35.85 - h) * 0.85, 0.0, 1.95)
    )


@lru_cache(maxsize=4)
def design(stock=DEFAULT):
    return setup(stock)


def adjust(height, stock=DEFAULT):
    stroke, extra = correction(height)
    return adjusted_commands(stroke, extra, stock)


def adjusted_commands(stroke, extra, stock=DEFAULT):
    """Direct fixed controls for the blind baselines and the RGB correction."""

    def drive(f):
        return commands(
            design(stock),
            dt=DT,
            goal=f,
            arm=0.45,
            sub=2.0,
            correction=stroke,
            after=RETURN,
        )

    u = drive(LOAD)
    if extra:
        v = drive(LOAD + extra)
        t = np.arange(0, 4270, 2)
        weight = smooth((t - BEGIN) / 400.0) - smooth((t - 3420) / 680.0)
        u += np.repeat(weight, round(0.002 / DT))[:, None] * (v - u)
    return u


def audit(m, q):
    """Enclose the free center panel and its entire bent chain in a sphere.

    Each corner is at most hypot(half the width, half the total arc length)
    from the center. Test separation against the frustum side planes.
    """
    from chop_camera import FOCAL, UV

    d = mj.MjData(m)
    radius = np.linalg.norm(np.r_[0.03175, 0.04445, 0.0001])
    eyes = [m.body("LINK_O2S_" + side + "_RGB").id for side in ("LEFT", "RIGHT")]
    local = []
    for row in q[:: round(0.001 / DT)]:
        d.qpos[:] = row
        mj.mj_kinematics(m, d)
        local.append(
            np.einsum(
                "ki,kij->kj", row[65:68] - d.xpos[eyes], d.xmat[eyes].reshape(2, 3, 3)
            )
        )
    xyz = np.stack(local)
    distances = (abs(xyz[:, :, :2]) * FOCAL - xyz[:, :, 2:] * UV) / np.hypot(FOCAL, UV)
    return ((distances.max(2) - radius).min(0) * 1e3).tolist()


def perform(
    mu=0.4,
    *,
    saved=None,
    adaptive=True,
    sparse=False,
    stock=DEFAULT,
    case_slide=None,
    pad_card=None,
    strong=False,
    fixed_change=None,
    low=False,
):
    if int(strong) + int(adaptive) + int(fixed_change is not None) > 1:
        raise ValueError("Fixed and adaptive return are separate policies")
    options = {
        "wrist": True,
        "low": low,
        "fric": mu,
        "stock": stock,
        "case_slide": case_slide,
        "pad_card": pad_card,
    }
    m = build(**options)
    _, q0, u = reference(stock)
    if strong:
        u = adjust(33.0, stock)
    if fixed_change is not None:
        u = adjusted_commands(*fixed_change, stock)
    x = position(m, el=OFFSET)[0]
    x[56:58] = [-0.145, 0.91]
    plan = np.zeros((3, len(u) // 8 + 1, 58))
    plan[0] = x
    sensor = Reader(build(True, **options)) if saved is None and adaptive else None
    decisions = {}
    images = {}
    seen = {}

    def action(q, t):
        key = f"wrist_{t}"
        image = sensor.read(q) if saved is None else saved[key]
        images[key] = image
        seen[t] = {"ms": t, **read(image, origin=LOW if low else P)}
        if t == LOOK[-1]:
            estimated = plateau([seen[v] for v in LOOK])
            stroke, force = correction(estimated)
            decisions.update(
                observed_mm=estimated,
                additional_travel_mm=stroke,
                additional_preload_n=force,
                first_allowed_ms=BEGIN,
                delay_ms=BEGIN - t,
            )
            if stroke or force:
                cmd = adjust(estimated, stock)
                np.testing.assert_array_equal(u[: BEGIN * 8], cmd[: BEGIN * 8])
                return (BEGIN - t) * 8, cmd[BEGIN * 8 :]

    rig = m.body(RIG).id
    collisions = 0

    def monitor(i, d):
        nonlocal collisions
        if d.ncon and np.any(m.geom_bodyid[d.contact.geom] == rig):
            collisions += 1

    try:
        gate = (
            {t * 8: lambda q, t=t: action(q, t) for t in (LOOK if sparse else SHOW)}
            if adaptive
            else {}
        )
        tr = simulate(m, ("packet", "ace"), q0, u, plan, guard=gate, monitor=monitor)
    finally:
        if sensor:
            sensor.close()
    stats, extra = analyze(tr, stock, DT)
    clear = audit(m, tr["qpos"])
    for t, value in seen.items():
        if value["accepted"]:
            value["audit_mm"] = float(
                abs(value["height_mm"] - extra["exposed_mm"][8 * t])
            )
    stats.update(
        camera=spec(m),
        friction=mu,
        adaptive=adaptive,
        decision=decisions,
        wrist=list(seen.values()),
        head_clearance_mm=clear,
        rig_contact_steps=collisions,
    )
    stats["passed"] &= min(clear) > 0.0 and not collisions
    extra.update(images)
    return m, tr, stats, extra


def record(*, check=False, saved=False):
    require_alignment(fresh=not (check or saved))
    src = np.load(OUT / (NAME + ".npz")) if saved or check else None
    try:
        _m, tr, stats, extra = perform(saved=src)
    finally:
        if src is not None:
            src.close()
    print(stats, flush=True)
    return archive(NAME, build(True, wrist=True, fric=0.4), tr, stats, extra, check)


def trial(job):
    mu, adaptive = job
    m, tr, r, _ = perform(mu, adaptive=adaptive, sparse=True)
    p = physical(m, tr)
    a = {
        "mu": mu,
        "adaptive": adaptive,
        "passed": r["passed"] and p["actuator_checks"],
        "decision": r["decision"],
        "peak_mm": r["max_exposed_mm"],
        "final_mm": r["end_exposed_mm"],
        "packet_drift_mm": r["packet_drift_mm"],
        "median_thumb_force_n": float(
            np.median(tr["normal_n"][2800 * 8 : 3400 * 8, 1, 1])
        ),
        "contact_steps_rig": r["rig_contact_steps"],
        "state_sha256": p["state_sha256"],
    }
    print(
        mu,
        adaptive,
        a["passed"],
        np.round([a["final_mm"], a["packet_drift_mm"]], 3),
        flush=True,
    )
    return a


def trials(workers):
    jobs = [(mu, b) for mu in MUS for b in (False, True)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        values = list(pool.map(trial, jobs))
    (OUT / "wrist_trials.json").write_text(
        json.dumps(values, indent=2, allow_nan=False) + "\n"
    )
    return check_trials()


def check_trials():
    rows = json.loads((OUT / "wrist_trials.json").read_text())
    for i, mu in enumerate(MUS):
        fixed, active = rows[i * 2 : i * 2 + 2]
        assert (
            not fixed["adaptive"]
            and active["adaptive"]
            and fixed["mu"] == active["mu"] == mu
        )
        for r in (fixed, active):
            assert not r["contact_steps_rig"]
        if not active["decision"]["additional_travel_mm"]:
            assert active["state_sha256"] == fixed["state_sha256"]
        if mu == 0.4:
            assert active["passed"] and not fixed["passed"]
            assert (
                active["state_sha256"]
                == json.loads((OUT / (NAME + ".json")).read_text())["state_sha256"]
            )
    print(
        "Wrist-adapted",
        sum(r["passed"] for r in rows[1::2]),
        "fixed",
        sum(r["passed"] for r in rows[::2]),
        "of",
        len(MUS),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--saved", action="store_true")
    ap.add_argument("--trials", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.trials:
        if args.check:
            check_trials()
        else:
            trials(args.workers)
    else:
        record(check=args.check, saved=args.saved)
