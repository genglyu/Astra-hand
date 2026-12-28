"""Two Wave wrists. Look away, mimic a take and keep a free coin on one palm."""

import argparse
from contextlib import nullcontext

import numpy as np
from dual_plan import plan
from dual_trial import MIRROR, NQ, RANGES, SIDES, archive, local, model, simulate
from dual_vision import Pair, cross_check, extrinsics, observe
from magic_model import OUT
from scipy.spatial.transform import Rotation
from wrist_drop import OPEN, offscreen
from wrist_review import TIMES, pair

AUDIT = (200, 1300, 1360, 1420, 1480, 1800, 2300, 3140, 4340)
NAMES = {"left": "dualleft", "right": "dualright"}


class Withheld(ValueError):
    """Do not issue the next motion segment when current evidence is inadequate."""


def gate_before(first, second):
    return bool(
        pair(first, second, "pinch")
        and first["cross"]["accepted"]
        and second["cross"]["accepted"]
    )


def assess(m, r, side, decision):
    """Post-trial measurements only. No truth or force data reach the policy."""
    n = round(0.001 / m.opt.timestep)
    j = SIDES.index(side)
    q = r["qpos"]
    rel = local(q, r["palm"][:, j])
    pos = rel[:, :3] * 1e3
    normal = Rotation.from_quat(rel[-1, 3:], scalar_first=True).as_matrix()[:, 2]
    tilt = float(np.degrees(np.arccos(np.clip(abs(normal[0]), 0, 1))))
    f = r["loads"][:, j]
    early = slice(160 * n, 1240 * n)
    duty = float(np.mean(f[early, 1:3].min(1) > 0.01))
    other = float(f[: 1240 * n][:, [0, 3, 4, 5]].max())
    grip = np.median(f[early, 1:3], axis=0)
    empty = float(r["loads"][:, 1 - j].max())
    report = {
        "passed": False,
        "pinch_share": duty,
        "median_thumb_index_n": grip.tolist(),
        "other_early_digit_or_palm_n": other,
        "opposite_hand_peak_n": empty,
    }
    palm = np.flatnonzero(f[:, 0] > 0.001)
    extra = {"coin_in_hand_mm": pos}
    if not len(palm):
        return dict(report, reason="missed palm"), extra
    caught = int(palm[0])
    contact = np.flatnonzero(r["overlap_m"][:caught, j] > 0.0)
    if not len(contact) or caught - contact[-1] < 4:
        return dict(report, reason="incomplete flight"), extra
    last = int(contact[-1])
    fly = q[last + 1 : caught + 1, NQ : NQ + 3]
    t = np.arange(len(fly)) * m.opt.timestep
    pred = (
        fly[0]
        + np.outer(t / m.opt.timestep, fly[1] - fly[0])
        + 0.5 * np.outer(t * (t - m.opt.timestep), m.opt.gravity)
    )
    err = float(np.max(np.linalg.norm(fly - pred, axis=1)) * 1e6)
    fall = float((fly[0, 2] - fly[-1, 2]) * 1e3)
    slip = float(np.linalg.norm(pos[1240 * n] - pos[0]))

    def rest(stop):
        window = slice(stop - 300 * n, stop)
        p = pos[stop - 1]
        drift = float(np.max(np.linalg.norm(pos[window] - p, axis=1)))
        support = float(np.mean(f[window, 0] > 0.003))
        ok = bool(
            drift < 0.2
            and support > 0.9
            and 17.0 < p[0] < 26.0
            and abs(p[1]) < 21.0
            and 44.0 < p[2] < 91.0
        )
        return {
            "stable": ok,
            "drift_mm": drift,
            "support_fraction": support,
            "center_mm": p.tolist(),
        }

    before = rest(3380 * n)
    after = rest(len(f))
    peak = r["overlap_m"].max(0) * 1e3
    visible = offscreen(m, q)
    ok = bool(
        duty > 0.996
        and other < 0.001
        and empty == 0.0
        and slip < 1.2
        and 70.0 < (caught - last) / n < 155.0
        and 45.0 < fall < 85.0
        and err < 0.1
        and tilt < 13.0
        and before["stable"]
        and after["stable"]
        and peak[j] < 0.60
        and max(np.delete(peak, j)) < 1.0e-6
        and not r["other_contacts"]
        and visible["checked_ms"] == visible["outside_both"]
        and decision["open_ms"] == OPEN
    )
    return dict(
        report,
        passed=ok,
        initial_drift_mm=slip,
        last_contact_ms=last / n,
        palm_contact_ms=caught / n,
        free_ms=(caught - last - 1) / n,
        drop_mm=fall,
        ballistic_residual_um=err,
        before=before,
        after=after,
        final_tilt_deg=tilt,
        peak_palm_force_n=float(f[:, 0].max()),
        head_audit=visible,
    ), extra


def perform(
    side,
    *,
    saved=None,
    angle=9.0,
    preload=0.38,
    inspect=True,
    mask=(),
    optical_override=None,
    **config,
):
    m = model(**config)
    n = round(0.001 / m.opt.timestep)
    d, p, cmd = plan(m, side, angle=angle, preload=preload)
    idx = SIDES.index(side)
    other = SIDES[1 - idx]
    who = RANGES[idx]
    # The prop hand stays pinched until the first gate. After release,
    # keep the fingers folded unless *both* pairs at rest agree.
    hold = cmd.copy()
    hold[:, who] = cmd[0, who]
    closed = cmd.copy()
    closed[OPEN * n :, who] = cmd[OPEN * n, who]
    sensor = Pair(lambda: model(True, **config), saved)
    decision = {"release_ms": None, "open_ms": None}
    observations = {}
    used = {}

    def picture(q, k, t):
        im = sensor.read(q, k, t)
        if (k, t) in mask:
            im = np.zeros_like(im)
        if optical_override is not None:
            im = optical_override(k, t, im)
        used[k, t] = im
        return im

    def fresh(k, a, b):
        return not np.array_equal(used[k, a], used[k, b])

    def gate(q, t):
        item = observe(picture(q, side, t), side)
        observations[t] = dict(ms=t, **item)
        if t in TIMES[:2]:
            view = extrinsics(m, q[:NQ])
            observations[t]["cross"] = cross_check(
                view, item, picture(q, other, t), side
            )
        if t == TIMES[1]:
            if not (
                gate_before(observations[TIMES[0]], observations[t])
                and all(fresh(k, TIMES[0], t) for k in SIDES)
            ):
                raise Withheld("Pinch or second wrist unconfirmed at 1160 ms")
            decision["release_ms"] = 1200
            np.testing.assert_array_equal(closed[: 1200 * n], hold[: 1200 * n])
            return (1200 - t) * n, closed[1200 * n :]
        if t in (TIMES[3], TIMES[5]):
            k = TIMES[2] if t == TIMES[3] else TIMES[4]
            key = "first_pair" if t == TIMES[3] else "last_pair"
            decision[key] = fresh(side, k, t) and pair(
                observations[k], observations[t], "palm"
            )
            if (
                t == TIMES[5]
                and decision["first_pair"]
                and decision["last_pair"]
                and all(fresh(side, a, b) for a in TIMES[2:4] for b in TIMES[4:])
            ):
                decision["open_ms"] = OPEN
                return (OPEN - t) * n, cmd[OPEN * n :]

    try:
        guard = {t * n: lambda q, t=t: gate(q, t) for t in TIMES}
        r = simulate(m, d, p, hold, guard=guard)
        np.testing.assert_array_equal(
            r["ctrl"][:, :44], cmd if decision["open_ms"] else closed
        )
        if inspect:
            for t in (*AUDIT, *TIMES[2:]):
                for k in SIDES:
                    if (k, t) not in used:
                        sensor.read(r["qpos"][t * n], k, t)
    finally:
        sensor.close()
    report, extra = assess(m, r, side, decision)
    # Compare with coin truth strictly after the episode. Encoder and RGB
    # arrays in the controller cannot index this post-hoc information.
    for t, item in observations.items():
        if item["accepted"]:
            p_est = (MIRROR if idx else np.eye(3)) @ item["center_mm"]
            item["center_error_mm"] = float(
                np.linalg.norm(p_est - extra["coin_in_hand_mm"][t * n])
            )
    report.update(
        action="empty take",
        holding_hand=side,
        decision=decision,
        observations=list(observations.values()),
    )
    return m, r, report, extra | sensor.images


def record(side, check=False):
    name = NAMES[side]
    with np.load(OUT / (name + ".npz")) if check else nullcontext() as src:
        _, r, info, extra = perform(side, saved=src)
    print(
        side,
        info["decision"],
        info["passed"],
        info.get("free_ms"),
        info.get("drop_mm"),
        info.get("after"),
        flush=True,
    )
    return archive(name, model(True), r, info, extra, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("side", choices=["left", "right", "both"], default="both", nargs="?")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    for k in ("left", "right") if args.side == "both" else [args.side]:
        record(k, args.check)
