"""Thumb-driven rise of one elastic card inside a windowed case. No thread or magnets."""

import argparse
from functools import lru_cache

import numpy as np
from elastic_card import LENGTH
from magic_model import OUT
from magic_record import archive
from magic_rise_model import DEFAULT, build, dimensions
from magic_rise_plan import commands, packpose, position, setup
from magic_vision import Eye, palm_pose, rise
from scipy.spatial.transform import Rotation
from t800_trial import simulate

NAME = "rise"
LOOK = 2170
RECHECK = 3300
DELAY = 40
DT = 0.000125
LOAD = 2.50
OFFSET = -10.0


@lru_cache(maxsize=4)
def reference(stock=DEFAULT, force=LOAD, dt=DT):
    design = setup(stock)
    _, t, _, q, _ = design
    cmd = commands(design, dt=dt, goal=force, arm=0.45, sub=2.0)
    slot, _ = dimensions(stock)
    pose = packpose(t, z=slot - stock.thickness_mm * 0.5 - 0.12)
    return t, np.r_[q, pose], cmd


def analyze(d, stock, dt):
    local = d["local"]
    q = d["qpos"]
    rate = round(0.001 / dt)
    rot = Rotation.from_quat(local[:, 25:29], scalar_first=True)
    travel = rot.inv().apply(local[:, 29:32] - local[:, 22:25]) * 1000.0
    # The center panel is free. Traverse both articulated halves to reconstruct
    # the physical top and bottom edges and deviation from their chord.
    N = stock.panels // 2
    bends = q[:, 72:]
    card = Rotation.from_quat(q[:, 68:72], scalar_first=True)
    sections = np.empty((len(q), stock.panels + 1, 3))
    for side, start in [(-1, 0), (1, N)]:
        j = N + (side == 1)
        sections[:, j] = q[:, 65:68] + card.apply([0.0, side * 0.5 * stock.pitch, 0.0])
        angle = np.zeros(len(q))
        for k in range(N):
            angle += bends[:, k + start]
            direction = card.apply(
                np.c_[np.zeros(len(q)), np.cos(angle), np.sin(angle)]
            )
            sections[:, j + side] = sections[:, j] + side * stock.pitch * direction
            j += side
    box = Rotation.from_quat(q[:, 61:65], scalar_first=True)
    edge = box.inv().apply(sections[:, -1] - q[:, 58:61]) * 1000.0
    # The face of the case is 91.4 mm long; use the lip, not the card center.
    exposed = edge[:, 1] - 45.7
    root = sections[:, 0, None, :]
    chord = (
        root
        + (sections[:, -1, None, :] - root)
        * np.linspace(0.0, 1.0, stock.panels + 1)[:, None]
    )
    sag = np.linalg.norm(sections - chord, axis=-1).max(1) * 1000.0
    rigid = np.linalg.norm(np.diff(sections, axis=1), axis=2)
    err = float(abs(rigid - stock.pitch).max() * 1.0e6)
    slip = np.linalg.norm(local[:, 22:25] - local[0, 22:25], axis=1) * 1000.0
    spin = (rot * rot[0].inv()).magnitude() * 180.0 / np.pi
    active = slice(820 * rate, 3550 * rate)
    pressure = d["normal_n"][active, 1, 1]
    hold = slice(1840 * rate, 2480 * rate)
    overlap = d["penetration_m"].max(0) * 1.0e3
    passed = bool(
        exposed[0] < 0.0
        and 31.0 < exposed.max() < 44.0
        and exposed[hold].min() > 29.0
        and np.ptp(exposed[hold]) < 2.0
        and exposed[-1] < 0.0
        and np.abs(travel[-1, 1]) < 1.5
        and slip.max() < 7.0
        and spin.max() < 12.0
        and err < 1e-6
        and (pressure > 0.005).mean() > 0.80
        and np.all(overlap < [0.3, 0.10, 0.07, 0.2])
    )
    stats = {
        "passed": passed,
        "stock": stock.specs(),
        "max_exposed_mm": float(exposed.max()),
        "exposed_at_check_mm": float(exposed[LOOK * rate]),
        "end_exposed_mm": float(exposed[-1]),
        "center_rise_mm": float(np.ptp(travel[:, 1])),
        "hold_drift_mm": float(np.ptp(exposed[hold])),
        "return_error_mm": float(travel[-1, 1] - travel[0, 1]),
        "packet_drift_mm": float(slip.max()),
        "packet_rotation_deg": float(spin.max()),
        "thumb_contact_fraction": float((pressure > 0.005).mean()),
        "peak_flexion_deg": float(abs(np.degrees(bends)).max(initial=0.0)),
        "peak_bow_mm": float(sag.max()),
        "max_length_error_um": err,
        "sheet_length_mm": LENGTH * 1e3,
    }
    return stats, {"exposed_mm": exposed, "bow_mm": sag}


def feedback(result):
    """An RGB residual in a pre-calibrated pose, not a friction estimate."""
    x = result["visible_mm"]
    if (
        result["strips"] < 8
        or result["span_mm"] > 2.0
        or x is None
        or not 6.5 < x < 16.0
    ):
        raise ValueError(
            "Return readout missing, ambiguous or outside the correction range"
        )
    return float(np.clip((x - 8.66) * 3.25, 0.0, 4.1))


def perform(
    *,
    stock=DEFAULT,
    friction=0.20,
    force=LOAD,
    dt=DT,
    guard=True,
    saved=None,
    adaptive=False,
    case_slide=None,
    pad_card=None,
):
    options = {
        "stock": stock,
        "fric": friction,
        "dt": dt,
        "case_slide": case_slide,
        "pad_card": pad_card,
    }
    m = build(**options)
    grip, init, cmd = reference(stock, force, dt)
    target, _ = position(m, el=OFFSET)
    plan = np.zeros((3, len(cmd) // round(0.001 / dt) + 1, 58))
    plan[0] = target
    eye = Eye(m, lambda: build(True, **options), saved)
    observations = {}

    def read(q, key):
        image, R, o = eye.read(q, key)
        observations[key] = rise(image, R, o, palm_pose(m, q), grip)
        return observations[key]

    def check_top(q):
        result = read(q, "top")
        print("Top edge", result, flush=True)
        if not result["accepted"]:
            raise ValueError("No reliable card edge. Return stroke withheld.")

    def check_shift(q):
        result = read(q, "return")
        result["high_enough_to_return"] = result.pop("accepted")
        result["correction_mm"] = delta = feedback(result)
        result.update(accepted=True, time_ms=RECHECK, delay_ms=DELAY)
        if delta:
            revised = commands(
                setup(stock),
                dt=dt,
                goal=force,
                arm=0.45,
                sub=2.0,
                correction=delta,
                after=RECHECK + DELAY,
            )
            start = round((RECHECK + DELAY) * 0.001 / dt)
            np.testing.assert_array_equal(cmd[:start], revised[:start])
            return round(DELAY * 0.001 / dt), revised[start:]

    try:
        gate = {round(LOOK * 0.001 / dt): check_top} if guard else {}
        if adaptive:
            if not guard:
                raise ValueError("Return feedback requires the robot camera")
            gate[round(RECHECK * 0.001 / dt)] = check_shift
        trial = simulate(m, ("packet", "ace"), init, cmd, plan, guard=gate)
        if guard:
            read(trial["qpos"][round(0.50 / dt)], "start")
            read(trial["qpos"][-1], "end")
    finally:
        eye.close()
    stats, extra = analyze(trial, stock, dt)
    stats.update(slide_mu=friction, adaptive_return=adaptive)
    if guard:
        stats["rgb"] = observations
        stats["time_ms"] = LOOK
        stats["passed"] &= not (
            observations["start"]["accepted"] or observations["end"]["accepted"]
        )
        extra.update(eye.photos)
    return m, trial, stats, extra


def record(*, check=False, saved=False, adaptive=False):
    name = "guidedrise" if adaptive else NAME
    mu = 0.4 if adaptive else 0.2
    _, trial, stats, extra = perform(
        saved=OUT / (name + ".npz") if saved or check else None,
        friction=mu,
        adaptive=adaptive,
    )
    print(stats, flush=True)
    return archive(name, build(True, fric=mu), trial, stats, extra, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--saved", action="store_true")
    p.add_argument("--adaptive", action="store_true")
    record(**vars(p.parse_args()))
