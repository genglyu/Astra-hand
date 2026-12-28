"""Look past two curled fingers using a small, reversible change of grip.

The decision functions take only the wrist image history. The experiment is
deliberately limited to a familiar coin and a prepared landing corridor.
"""

import argparse
from contextlib import nullcontext

import numpy as np
from magic_coin import model
from magic_drop import analyze
from magic_drop_plan import DURATION, change, initial
from magic_model import OUT
from magic_record import archive
from palm_drop import BEFORE, VERIFY, trajectory
from t800_trial import simulate
from wrist_coin import locate, phase
from wrist_drop import LEAD, OPEN, offscreen, pair
from wrist_preflight import require_alignment
from wrist_sensor import LOW, RIG, P, Reader, spec

NAME = "peekdrop"
LOW_NAME = "lowdrop"
START = (2940, 3000)
CONFIRM = (3280, 3340)
PHOTOS = (*BEFORE, *START, *CONFIRM)
ANGLE = 8.0


def adjust(degrees=ANGLE):
    delta = np.zeros(22)
    delta[[9, 13]] = -np.radians(degrees)
    return delta


def fresh(previous, current, a, b, goal):
    return not np.array_equal(previous, current) and pair(a, b, goal)


def perform(
    *,
    saved=None,
    active=True,
    mask=(),
    angle=9.0,
    preload=0.38,
    level=False,
    follow=False,
    low=False,
    degrees=ANGLE,
    inspect=True,
    **options,
):
    m = model(wrist=True, low=low, **options)
    n = round(0.001 / m.opt.timestep)
    refs, path = trajectory(m, level=level, preload=preload)
    if follow:
        from catch_arm import advance

        if level:
            raise ValueError("Select one right-arm program")
        path = advance(path)
    commands = np.repeat(refs[:1], len(refs), axis=0)
    closed = refs.copy()
    closed[OPEN * n :] = refs[OPEN * n]
    shift = adjust(degrees)
    t = np.arange(0, DURATION, 2)
    bent = change(t, START[-1] + LEAD, 3220, np.zeros_like(shift), shift)
    relaxed = closed + bent.repeat(n * 2, axis=0)
    open_relaxed = refs + (
        bent + change(t, OPEN, 3990, shift, np.zeros_like(shift))
    ).repeat(n * 2, axis=0)
    camera = (
        Reader(model(True, wrist=True, low=low, **options)) if saved is None else None
    )
    rig = m.body(RIG).id
    ob = {}
    photos = {}
    decision = {"release": False, "peek_ms": None, "open_ms": None}
    strikes = 0

    def look(q, t):
        key = f"wrist_{t}"
        im = camera.read(q) if camera else saved[key]
        photos[key] = im
        est = locate(
            im if t not in mask else np.zeros_like(im), origin=LOW if low else P
        )
        ob[t] = {"ms": t, "masked": t in mask, **est, "phase": phase(est)}

    def test(moments, goal):
        a, b = moments
        return fresh(photos[f"wrist_{a}"], photos[f"wrist_{b}"], ob[a], ob[b], goal)

    def gate(q, t):
        look(q, t)
        if t == BEFORE[-1]:
            if not test(BEFORE, "pinch"):
                raise ValueError("No reliable pinch. Do not release.")
            decision["release"] = True
            k = (t + LEAD) * n
            np.testing.assert_array_equal(closed[:k], commands[:k])
            return LEAD * n, closed[k:]
        if t == START[-1]:
            decision["initial_pair"] = test(START, "palm")
            if active and not decision["initial_pair"]:
                k = (t + LEAD) * n
                np.testing.assert_array_equal(relaxed[:k], closed[:k])
                decision["peek_ms"] = t + LEAD
                return LEAD * n, relaxed[k:]
        if t == CONFIRM[-1]:
            decision["second_pair"] = test(CONFIRM, "palm")
            if decision["second_pair"]:
                decision["open_ms"] = OPEN
                op = open_relaxed if decision["peek_ms"] else refs
                return (OPEN - t) * n, op[OPEN * n :]

    def contact(i, d):
        nonlocal strikes
        if d.ncon and rig in m.geom_bodyid[d.contact.geom]:
            strikes += 1

    try:
        obs = {t * n: lambda q, t=t: gate(q, t) for t in PHOTOS}
        r = simulate(
            m, ("token",), initial(angle), commands, path, guard=obs, monitor=contact
        )
        if inspect:
            look(r["qpos"][4340 * n], 4340)
    finally:
        if camera:
            camera.close()
    expected = relaxed if decision["peek_ms"] else closed
    if decision["open_ms"] is not None:
        expected = open_relaxed if decision["peek_ms"] else refs
    np.testing.assert_array_equal(expected, r["ctrl"][:, :22])
    stats, extra = analyze(m, r)
    pos = r["local"][:, 22:25] * 1000.0
    for t, record in ob.items():
        if record["accepted"]:
            record["audit_mm"] = float(np.linalg.norm(record["center_mm"] - pos[t * n]))
    settled = pos[(VERIFY - 300) * n : VERIFY * n]
    p = settled[-1]
    stable = bool(
        17.0 < p[0] < 26.0
        and abs(p[1]) < 21.0
        and 44.0 < p[2] < 91.0
        and np.max(np.linalg.norm(settled - p, axis=1)) < 0.2
        and np.mean(r["normal_n"][(VERIFY - 300) * n : VERIFY * n, 0, 0] > 0.003) > 0.90
    )
    displacement = float(np.linalg.norm(pos[CONFIRM[-1] * n] - pos[START[-1] * n]))
    delta = r["qpos"][3220 * n, 34:56] - r["qpos"][START[-1] * n, 34:56]
    stats.update(
        decision=decision,
        active=active,
        uncover_deg=float(degrees),
        wrist=list(ob.values()),
        settled_at_check=stable,
        rig_contact_steps=strikes,
        center_mm=p.tolist(),
        measured_mcp_deg=np.degrees(delta[[9, 13]]).tolist(),
        during_peek_mm=displacement,
        passed=bool(stats["passed"] and decision["open_ms"] and stable and not strikes),
    )
    if inspect:
        head = offscreen(m, r["qpos"], range(1080, VERIFY + 1))
        if follow:
            stats["arm_action"] = "advance_then_turn"
        stats.update(camera=spec(m), head_audit=head)
        stats["passed"] &= head["outside_both"] == head["checked_ms"]
    return m, r, stats, extra | photos


def record(check=False, saved=False, follow=False, low=False):
    from catch_arm import NAME as catch_name

    name = LOW_NAME if low else catch_name if follow else NAME
    require_alignment(fresh=not (check or saved), low=low)
    with np.load(OUT / (name + ".npz")) if check or saved else nullcontext() as src:
        _m, r, info, data = perform(
            saved=src, follow=follow or low, low=low, active=not low
        )
    print(info, flush=True)
    return archive(name, model(True, wrist=True, low=low), r, info, data, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--saved", action="store_true")
    p.add_argument(
        "--low",
        action="store_true",
        help="Use the 30 mm lens position, arm follow and no finger adjustment",
    )
    p.add_argument(
        "--follow",
        action="store_true",
        help="Advance, then turn the right palm into the fall",
    )
    record(**vars(p.parse_args()))
