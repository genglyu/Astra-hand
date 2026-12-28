"""Optional small toss. The only outputs are arm reference and hand servo targets.

The upward and downward acceleration comes from the arm. Finger opening,
closing and short lateral motion are timed separately. The parameters were
selected offline on the coupled simulation, including the subsequent transfer.
"""

import mujoco as mj
import numpy as np
from scipy.interpolate import BPoly, CubicSpline
from t800_plan import smooth
from t800_trial import AR

# Speed (m/s), nominal duration (ms), clearance (mm), opening gain,
# ramp / start / pulse length (ms), transverse offsets (mm), delay (ms),
# rise correction (mm), four gains and seven joint trims (mrad).
FLICK = (
    0.3322018171653861,
    63.97616958398786,
    -0.9863426598336624,
    1.2552732648302432,
    32.21411643075486,
    -23.28338937620728,
    32.23294024061903,
    1.1515817412475335,
    -3.1647468987180627,
    3.800748085695509,
    -0.27600490958494106,
    1.2645971093999087,
    1.1595535376844852,
    0.9156998024711511,
    0.9366661819010413,
    10.71417683155073,
    -4.261318608590427,
    -42.064913427771835,
    14.332209099109711,
    -15.348258839483368,
    -30.35643226155034,
    19.71460363034472,
)


def impulse(bench, app, params=FLICK):
    ik = bench.ik
    rest = app[0][0, -1]
    hq = app[1][-1]
    dq = app[1][0] - hq

    def deriv(q):
        ik.fk(q)
        mj.mj_comPos(ik.m, ik.p.d)
        mj.mj_jacBody(ik.m, ik.p.d, ik.jac[:3], ik.jac[3:], ik.p.k)
        M = np.diag([1.0, 1.0, 1.0, 1.0, 1.0, 0.64, 1.0])
        return M @ np.linalg.pinv(ik.jac[:, AR] @ M)[:, :3]

    q = rest[AR]
    inverse = deriv(q)
    curv = [(deriv(q + w * 0.0001) - deriv(q - w * 0.0001)) / 0.0004 for w in inverse.T]

    (
        speed,
        duration,
        gap,
        opening,
        spread,
        start,
        width,
        x,
        y,
        offset,
        k,
        at0,
        at1,
        at2,
        at3,
        at4,
        dy1,
        dy2,
        cd,
        cmd,
        wd,
        tilt,
    ) = params
    end = start + width
    # initial acceleration, ballistic parabola with additional hand rise,
    # brake to a neutral position before changing wrist orientation
    t0 = 120
    total = 550
    tick = np.arange(total + 1)
    t = tick - t0
    times = [-120, -100, 0.0, duration, duration + 100.0, 330.0, total - t0]
    z1 = speed * 50
    z2 = z1 + speed * duration - 0.004905 * duration**2 + gap
    sv = speed - 0.00981 * duration
    z3 = z2 + sv * 45
    za = [
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [z1, speed, -0.004],
        [z2, sv, -0.004],
        [z3, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ]
    Z = BPoly.from_derivatives(times, za)(t)
    sc = smooth((t + 10.0) / (duration + 15.0)) * (
        1.0 - smooth((t - duration - 62.0) / 174.0)
    )
    Z += k * (smooth((t + 5.0) / 40.0) - smooth((t - 35.0) / 41.0))
    P = np.c_[x * sc, y * sc, Z] @ bench.B.T * 0.001
    # Taylor expansion of IK near rest
    out = np.broadcast_to(rest, (len(t), 58)).copy()
    out[:, AR] += P @ inverse.T
    for i in range(3):
        out[:, AR] += (P[:, i : i + 1] * P) @ curv[i].T
    spline = CubicSpline(tick * 0.001, out, bc_type="clamped")
    plan = np.stack([spline(tick * 0.001, j) for j in range(3)])
    nf = smooth((t[:-1:2] - start) / spread) - smooth((t[:-1:2] - end) / spread)
    ctrl = hq + opening * (nf[:, None] * dq).repeat(4, 0)
    if offset != 0.0:
        ni = smooth((t[:-1:2] - start - offset) / spread) - smooth(
            (t[:-1:2] - end - offset) / spread
        )
        ctrl[:, 5:13] = hq[5:13] + opening * (ni[:, None] * dq[5:13]).repeat(4, 0)

    gain = [at0] * 5 + [at1] * 4 + [at2] * 4 + [at3] * 4 + [1.0] * 5
    u = hq + (ctrl - hq) * gain
    amp = (
        smooth((t[:-1:2] - start) / spread)
        - smooth((t[:-1:2] - start - width) / spread)
    ).repeat(4)
    for j, v in [(1, at4), (0, dy1), (3, dy2), (2, cd), (5, cmd), (6, wd), (9, tilt)]:
        u[:, j] += amp * v * 0.001
    u = u.clip(bench.ctrl["lo"], bench.ctrl["hi"])

    return plan, u


def airborne(leg):
    """Longest common interval in which neither shaft touches the hand."""
    touched = leg["contact"][:, :2].any(axis=1)
    changes = np.flatnonzero(np.diff(np.r_[False, ~touched, False])).reshape(-1, 2)
    if len(changes) == 0:
        return 0, 0
    return changes[(changes[:, 1] - changes[:, 0]).argmax()].tolist()


def measure(bench, leg):
    a, b = airborne(leg)
    # Use the centers of mass, including the off-center anti-roll sections.
    q = leg["qpos"][:, 58:72].reshape(-1, 2, 7)
    from hand import axis

    p = q[:, :, :3] + axis(q[:, :, 3:]) * bench.m.body("near").ipos[2]
    flight = p[a : b + 1]
    dt = leg["dt"]
    t = np.arange(len(flight))[:, None, None] * dt
    v = (flight[min(1, b - a)] - flight[0]) / dt
    pred = flight[0] + v * t + 0.5 * bench.m.opt.gravity * t * (t - dt)
    rods = leg["local"][:, 22:36].reshape(-1, 2, 7)
    centers = (rods[:, :, :3] * 1000 - bench.mid) @ bench.F.T
    along = centers[[0, -1], :, 0]
    return {
        "start_ms": a * dt * 1000,
        "end_ms": b * dt * 1000,
        "free_ms": (b - a) * dt * 1000,
        "common_rise_mm": ((flight[:, :, 2].max(0) - flight[0, :, 2]) * 1000).tolist(),
        "release_velocity_m_s": v[:, 2].tolist(),
        "gravity_error_um": float(1e6 * np.abs(pred - flight).max()),
        "vertical_error_um": float(1e6 * np.abs(pred[:, :, 2] - flight[:, :, 2]).max()),
        "axial_before_after_mm": along.tolist(),
        "axial_correction_mm": (along[1] - along[0]).tolist(),
        "last_200ms_in_hand": bool(np.all(leg["normal_n"][-400:, :2].sum(2) > 0.005)),
        "clear_of_table_and_block": bool(
            not leg["contact_force"][:, :4].any() and not leg["unexpected"]
        ),
    }
