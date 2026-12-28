"""French drop using a wrist image pair and a palm light curtain.

One free coin. The initial pinch must be seen by the wrist before release.
From then until reveal, three interruption channels alone gate the fingers.
Camera frames after release and the geometric audit are for scoring only.
"""

import argparse
from contextlib import nullcontext

import numpy as np
from magic_coin import model
from magic_drop import analyze
from magic_drop_plan import DURATION, FOLD, change, initial, plan
from magic_model import OUT
from magic_record import archive
from palm_optics import LANES, RACK, WIDE, Curtain
from t800_trial import simulate
from wrist_coin import locate, phase
from wrist_drop import LEAD, OPEN, gaze, offscreen, pair
from wrist_sensor import RIG, Reader, spec

NAME = "palmdrop"
CURL = FOLD.copy()
CURL[9:17] = [1.448, 0.026, 1.646, 1.282, 1.447, 0.006, 1.646, 1.28]
VERIFY = OPEN - LEAD
BEFORE = (1020, 1160)
DIAGNOSTIC = (
    1360,
    1420,
    1440,
    1510,
    1550,
    1600,
    1700,
    2100,
    2300,
    2600,
    2900,
    3060,
    3120,
    3180,
    3240,
    3300,
    3360,
    3380,
    3660,
    4000,
    4340,
)
TICKS = (*range(960, 1360, 20), *range(1360, 1800, 4), *range(1800, VERIFY + 1, 10))


def clear(samples):
    """Before release every optical path must be clear and reporting."""
    return all(tuple(samples.get(t, ())) == (0, 0, 0) for t in TICKS if t <= BEFORE[-1])


def decide(samples):
    """Input is just clocked interrupted fractions (in fifths) per channel."""

    def answer(reason, first=None):
        return {
            "open_ms": OPEN if reason == "confirmed" else None,
            "reason": reason,
            "arrival_ms": first,
        }

    if not clear(samples):
        return answer("obstructed before release")
    if any(
        t not in samples
        or len(samples[t]) != 3
        or any(k not in range(6) for k in samples[t])
        for t in TICKS
    ):
        return answer("missing sample")
    if any(any(samples[t]) for t in TICKS if t < 1360):
        return answer("premature interruption")
    # Require an actual passage through the upper path, followed by a
    # response at the finger-side lower path, then a low profile.
    upper = [t for t in TICKS if 1360 <= t <= 1552 and samples[t][2] >= 4]
    distal = [t for t in TICKS if 1360 <= t <= 1580 and samples[t][1] >= 4]
    if not upper or not distal or not 0 <= min(distal) - min(upper) <= 64:
        return answer("arrival not verified")
    if any(
        not (samples[t][0] >= 4 and samples[t][1] >= 4 and samples[t][2] == 0)
        for t in TICKS
        if t >= VERIFY - 440
    ):
        return answer("no stable low profile", min(upper))
    return answer("confirmed", min(upper))


def trajectory(m, level=False, preload=0.38):
    refs, path = plan(m, level=level, preload=preload)
    gaze(path)
    n = round(0.001 / m.opt.timestep)
    t = np.arange(0, DURATION, 2)
    refs += (
        change(t, 1800, 2280, FOLD, CURL) + change(t, OPEN, 3990, CURL, FOLD)
    ).repeat(2 * n, axis=0)
    return refs, path


def perform(
    *,
    saved=None,
    missing=None,
    angle=9.0,
    preload=0.38,
    level=False,
    score_images=True,
    inspect=True,
    wide=False,
    **options,
):
    m = model(wrist=True, curtain="wide" if wide else True, **options)
    v = model(True, wrist=True, curtain="wide" if wide else True, **options)
    n = round(0.001 / m.opt.timestep)
    refs, path = trajectory(m, level=level, preload=preload)
    commands = np.repeat(refs[:1], len(refs), axis=0)
    closed = refs.copy()
    closed[OPEN * n :] = refs[OPEN * n]
    ear = Curtain(v, wide)
    eye = None if saved is not None else Reader(v)
    images = {}
    rgb = {}
    samples = {}
    raw = []
    decisions = {}
    watched = (m.body(RIG).id, m.body(RACK).id)
    strikes = [0, 0]

    def observe(q, t):
        key = f"wrist_{t}"
        im = eye.read(q) if eye else saved[key]
        images[key] = im
        item = locate(im)
        rgb[t] = {"ms": t, "control": t in BEFORE, "phase": phase(item), **item}

    def optical(q, t):
        z = ear.read(q)
        raw.append(z)
        if t != missing:
            samples[t] = z
        if t in BEFORE:
            observe(q, t)
            if t == BEFORE[-1]:
                if not (
                    clear(samples)
                    and pair(*(rgb[i] for i in BEFORE), "pinch")
                    and not np.array_equal(*(images[f"wrist_{i}"] for i in BEFORE))
                ):
                    raise ValueError("Initial optical check failed. Do not release.")
                decisions["released"] = True
                k = (t + LEAD) * n
                np.testing.assert_array_equal(closed[:k], commands[:k])
                return LEAD * n, closed[k:]
        if t == VERIFY:
            decisions.update(decide(samples))
            if decisions["open_ms"] is not None:
                return LEAD * n, refs[OPEN * n :]

    def audit(i, d):
        if d.ncon:
            ids = m.geom_bodyid[d.contact.geom]
            for j, b in enumerate(watched):
                if b in ids:
                    strikes[j] += 1

    try:
        gate = {n * t: lambda q, t=t: optical(q, t) for t in TICKS}
        r = simulate(
            m, ("token",), initial(angle), commands, path, guard=gate, monitor=audit
        )
        if score_images:
            for t in DIAGNOSTIC:
                observe(r["qpos"][t * n], t)
    finally:
        if eye:
            eye.close()
    opened = decisions["open_ms"] is not None
    np.testing.assert_array_equal(r["ctrl"][:, :22], refs if opened else closed)
    stats, extra = analyze(m, r)
    valid = bool(stats["passed"] and not any(strikes))
    stats.update(
        decision=decisions,
        bracket_contact_steps=strikes[0],
        rack_contact_steps=strikes[1],
        physical_hold=valid,
        passed=valid and opened,
        first_reveal_evidence_ms=VERIFY - 440,
        min_delay_ms=LEAD,
        missing_ms=missing,
    )
    if inspect:
        head = offscreen(m, r["qpos"], range(1080, VERIFY + 1))
        stats.update(
            camera=spec(v),
            optics_mass_g=float(m.body(RACK).mass[0] * 1e3),
            lanes_mm=(WIDE if wide else LANES).tolist(),
            head_audit=head,
            wrist=list(rgb.values()),
        )
        stats["passed"] &= head["outside_both"] == head["checked_ms"]
    extra.update(images)
    extra.update(beam_ms=np.array(TICKS), beam_counts=np.asarray(raw, np.uint8))
    return v, r, stats, extra


def record(check=False, saved=False, wide=False):
    name = "widedrop" if wide else NAME
    with np.load(OUT / (name + ".npz")) if check or saved else nullcontext() as src:
        v, r, info, data = perform(saved=src, wide=wide)
    print({k: item for k, item in info.items() if k != "wrist"}, flush=True)
    print([(h["ms"], h["phase"]) for h in info["wrist"]])
    return archive(name, v, r, info, data, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--saved", action="store_true")
    p.add_argument(
        "--wide", action="store_true", help="Replay the original 16 mm spacing"
    )
    record(**vars(p.parse_args()))
