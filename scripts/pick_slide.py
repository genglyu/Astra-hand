"""S1 table recovery when a direct opposed pinch would overextend a wrist.

Pull along the shaft with two fingers, or roll it inwards with one finger.
Neither contact support nor the object's resulting position is assumed.
After withdrawing, the supervisor must get two new optical measurements.
"""

from types import SimpleNamespace

import numpy as np
from pick_reach import JOINTS, SEED, SIGMA, UP, smooth
from pick_shape import frame, yaw
from pick_skill import Motion, path_time, support_rows
from pick_world import MOTORS, X_BOUNDS, Y_BOUND, parked
from scipy.interpolate import CubicSpline

HOOK = np.r_[
    0.62,
    -0.11,
    0.45,
    0.05,
    0.36,
    -0.14,
    -0.131,
    0.27,
    0.32,
    0.085,
    -0.083,
    0.35,
    0.68,
    0.12,
    0.083,
    0.31,
    0.62,
    0.06,
    -0.08,
    0.16,
    0.23,
    0.49,
]


def support_margin(p, shaft):
    """Room for an unknown ±16 mm axial COM and 3 mm of optical/rolling error."""
    x, y = p[:2]
    spare = 0.016 * np.abs(shaft[:2]) + 0.003
    return min(
        x - X_BOUNDS[0] - spare[0],
        X_BOUNDS[1] - x - spare[0],
        Y_BOUND - abs(y) - spare[1],
    )


def instructions(sight, *, edge_guard=False):
    side = int(sight.y > 0.0)
    reflect = 1 - 2 * side
    p = sight.center() * [1.0, reflect, 1.0]
    radial = p.copy()
    radial[2] = 0.0
    radial /= np.linalg.norm(radial)
    axis = np.array([np.cos(sight.heading), reflect * np.sin(sight.heading), 0.0])
    if radial @ axis < 0:
        axis = -axis
    # The target is the actual near portion, not a new pen initialization.
    distal = p - axis * 0.044
    if axis @ radial > 0.64:
        B = yaw(np.rad2deg(np.arctan2(axis[1], axis[0])))
        palm = distal + B @ np.array([-0.130, 0.0, 0.14225])
        grip = HOOK.copy()
        grip[[10, 14]] = [0.012, -0.012]
        yield (
            "pinch_draw",
            side,
            palm,
            B @ frame(55.0),
            -axis * 0.096,
            HOOK.copy(),
            grip,
        )
    n = radial - (axis @ radial) * axis
    if np.linalg.norm(n) > 0.25:
        n /= np.linalg.norm(n)
        if (
            edge_guard
            and axis @ radial > 0.64
            and support_margin(p - 0.092 * n, axis) < 0
        ):
            # A sideways sweep can move the heavy end past the desk edge.
            # Place the same pinch 7 mm inside the near cylindrical end.
            # The entire approach, retreat and clearance checks still apply.
            withdrawal = -axis * 0.096
            if support_margin(p + withdrawal, axis) > support_margin(p, axis):
                palm = p - 0.058 * axis + B @ np.array([-0.130, 0.0, 0.14225])
                yield (
                    "tip_draw",
                    side,
                    palm,
                    B @ frame(55.0),
                    withdrawal,
                    HOOK.copy(),
                    grip,
                )
        B = yaw(np.rad2deg(np.arctan2(radial[1], radial[0])))
        q = HOOK.copy()
        q[10] = 0.0
        q[13:17] = [-0.125, 0.175, 0.27, 0.32]
        palm = distal + n * 0.018 + B @ np.array([-0.131, -0.01, 0.145])
        yield "roll_in", side, palm, B @ frame(55.0), -n * 0.092, q, q


def extension(ik, sight, *, edge_guard=False):
    for name, side, p, R, delta, qopen, qgrip in instructions(
        sight, edge_guard=edge_guard
    ):
        seed = SEED.copy()
        seed[:5] = [0.81, -0.24, -0.88, -1.0, -0.45]
        x, e = ik.fit(p, R, seed, weight=0.26)
        if e > 0.16:
            continue
        high = 63.0
        swap = SIGMA if side else np.ones(8)

        def path(start, direction, base, R=R, swap=swap):
            samples = np.linspace(0, 1, 35)
            refs = [base]
            for s in samples[1:]:
                ref, e = ik.fit(
                    start + s * direction, R, refs[-1], weight=0.65, steps=22
                )
                if e > 0.22:
                    return None
                refs.append(ref)
            return CubicSpline(samples, np.array(refs) * swap)

        descent = path(p, UP * high * 0.001, x)
        if descent is None:
            continue
        draw = path(p, delta, x)
        if draw is None:
            continue
        rising = path(p + delta, UP * high * 0.001, draw(1.0) * swap)
        if rising is None:
            continue
        g = SimpleNamespace(pre=qopen, sag=np.zeros(22))
        enter = ik.approach(side, g, descent(1.0) * swap, 0.0)
        if enter is None:
            continue
        exit_path = ik.approach(side, g, rising(1.0) * swap, 0.0)
        if exit_path is None:
            continue
        sample = parked()
        js = JOINTS[side]
        feasible = True
        for curve, hand in [(descent, qopen), (draw, qgrip), (rising, qopen)]:
            sample[MOTORS[side]] = hand
            for u in np.linspace(0.0, 1.0, 17):
                sample[js] = curve(u)
                if not ik.clear(sample):
                    feasible = False
                    break
        if feasible:
            return (
                name,
                side,
                enter,
                descent,
                draw,
                rising,
                exit_path[::-1],
                qopen,
                qgrip,
            )
    from pick_rake import extend

    return extend(ik, sight)


def slide(io, ik, sight, run, *, edge_guard=False):
    recovery = extension(ik, sight, edge_guard=edge_guard)
    if recovery is None:
        return False
    name, side, enter, down, draw, up, exit_path, opening, grip = recovery
    from table_vision import locate

    executor = Motion(io)
    t, px = io.snap()
    executor.hold(24)
    now = locate(px, t)
    if (
        not io.gate.sight(now, io.tick)
        or np.linalg.norm(now.center() - sight.center()) > 0.0025
        or np.cos(now.heading - sight.heading) < 0.999
    ):
        run.enter(io.tick, "nudge", skill="reacquire", hand=("right", "left")[side])
        return True
    run.enter(
        io.tick,
        "nudge",
        skill=name,
        hand=("right", "left")[side],
        observation=[sight.x, sight.y, sight.heading],
    )
    if name in ("rake", "tip_roll"):
        io.watch_damping()
    js = JOINTS[side]
    hand = MOTORS[side]

    def sweep(ref, target=None):
        q = support_rows(io.current, len(ref) - 1, js, ref)
        if target is not None:
            q[:, hand] += smooth(np.arange(len(q))[:, None] / min(len(q) - 1, 625)) * (
                target - q[0, hand]
            )
        executor.stream(q)

    def travel(path, a, b, minimum):
        if name in ("rake", "tip_roll"):
            from pick_reach import RATE

            t = np.linspace(0.0, 1.0, 257)
            jac = path(a + (b - a) * smooth(t), 1)
            amp = (abs(jac) * ((30 * t**2 * (1 - t) ** 2)[:, None]) / RATE).max()
            n = max(minimum, round(1180.0 * amp))
        else:
            n = path_time(path, a, b, minimum)
        sweep(path(a + (b - a) * smooth(np.linspace(0.0, 1.0, n + 1))))

    def digits(target):
        sweep(np.broadcast_to(io.current[js], (251, len(js))), target)

    sweep(enter, opening)
    if name == "tip_roll":
        _roll_edge(
            io,
            run,
            ik,
            sight,
            side,
            opening,
            sweep,
            travel,
            executor,
            down,
            draw,
            up,
            exit_path,
        )
    else:
        travel(down, 1.0, 0.0, 580)
        digits(grip)
        travel(draw, 0.0, 1.0, 1330)
        digits(opening)
        travel(up, 0.0, 1.0, 580)
        sweep(exit_path, parked()[hand])
    executor.hold(230)
    return True


def _roll_edge(
    io,
    run,
    ik,
    sight,
    side,
    opening,
    sweep,
    travel,
    executor,
    down,
    draw,
    up,
    exit_path,
):
    """Reacquire after each short swipe, with the arm still above the table."""
    from pick_rake import extend
    from pick_reach import duration, interpolate

    hand = MOTORS[side]
    js = JOINTS[side]
    trace = run.events[-1]["swipes"] = []
    # A near-contact touch can move the shaft only a few mm at full extension.
    # New movement is authorized by fresh two-sided sightings only.
    for k in range(10):
        a = {"t": io.tick, "xy": [sight.x, sight.y], "heading": sight.heading}
        trace.append(a)
        travel(down, 1.0, 0.0, 370)
        executor.hold(38)
        travel(draw, 0.0, 1.0, 600)
        travel(up, 0.0, 1.0, 370)
        executor.hold(80)
        if k == 9 or io.tick > run.mission.horizon_ms - 18000:
            break
        s = executor.scan(152)
        if s is None:
            a["stop"] = "invisible"
            break
        a["shift_mm"] = float(
            1000.0
            * (np.linalg.norm(sight.center()[:2]) - np.linalg.norm(s.center()[:2]))
        )
        if a["shift_mm"] < 0.32 or np.cos(s.heading - sight.heading) < 0.985:
            a["stop"] = "no_progress"
            break
        next_route = extend(ik, s, previous=down(0.0))
        if (
            not next_route
            or next_route[0] != "tip_roll"
            or next_route[1] != side
            or not np.allclose(next_route[-1], opening)
        ):
            a["stop"] = "replan"
            break
        other = next_route[3](1.0)
        start = io.current[js]
        if abs(other - start).max() > 1.1:
            a["stop"] = "new_posture"
            break
        cross = interpolate(start, other, duration(start, other, 390))
        sample = io.current.copy()
        ok = True
        for row in cross[::15]:
            sample[js] = row
            if not ik.clear(sample):
                ok = False
                break
        if not ok:
            a["stop"] = "collision"
            break
        sight = s
        _, _, _, down, draw, up, exit_path, _, _ = next_route
        sweep(cross)
    sweep(exit_path, parked()[hand])
