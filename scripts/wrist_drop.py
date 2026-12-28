"""French Drop while looking away. The close-up camera gates release and reveal."""

import argparse

import mujoco as mj
import numpy as np
from chop_camera import SIZE as HEAD_SIZE
from chop_camera import project as head_project
from magic_coin import model, rim
from magic_drop import analyze
from magic_drop_plan import change, initial, plan
from magic_model import OUT
from magic_record import archive
from t800_trial import simulate
from wrist_coin import locate, phase
from wrist_preflight import require_alignment
from wrist_sensor import RIG, Reader, spec

LEAD = 40
OPEN = 3420
CHECKS = tuple(range(3060, 3721, 60))
SHOW = (
    200,
    1020,
    1160,
    *range(1260, 1601, 10),
    1700,
    1800,
    2200,
    2600,
    2900,
    *CHECKS,
    4000,
    4370,
)
NAMES = ("wristdrop", "delayed")
HOLD = 3540


def gaze(path):
    """Look up and to the left during the transfer."""
    t = np.arange(path.shape[1])
    first, last = path[0, [0, -1], 56:58]
    away = np.r_[-0.145, 0.91]
    x = (
        first
        + change(t, 180.0, 1080.0, first, away)
        + change(t, 3380.0, 4320.0, away, last)
    )
    path[0, :, 56:58] = x
    path[1, :, 56:58] = np.gradient(x, axis=0) * 1000.0
    path[2, :, 56:58] = np.gradient(path[1, :, 56:58], axis=0) * 1000.0


def offscreen(m, q, times=range(1080, 3381)):
    """Audit every millisecond of the diversion, independently from control."""
    d = mj.MjData(m)
    v = rim() * 0.001
    ids = [m.body("LINK_O2S_" + side + "_RGB").id for side in ("LEFT", "RIGHT")]
    margins = []
    for t in times:
        d.qpos[:] = q[t * round(0.001 / m.opt.timestep)]
        mj.mj_kinematics(m, d)
        points = d.xpos[-1] + v @ d.xmat[-1].reshape(3, 3).T
        far = []
        for k in ids:
            R = d.xmat[k].reshape(3, 3)
            if ((points - d.xpos[k]) @ R[:, 2]).min() <= 0.0:
                raise ValueError("Token crossing camera plane")
            uv = head_project(points, R, d.xpos[k])
            # A positive margin means one *common* image boundary excludes
            # the whole convex token, not merely that its center was outside.
            far.append(np.maximum(-uv.max(0), uv.min(0) - HEAD_SIZE).max())
        margins.append(far)
    return {
        "first_ms": times[0],
        "last_ms": times[-1],
        "checked_ms": len(times),
        "left_and_right_min_clearance_px": np.min(margins, axis=0).tolist(),
        "outside_both": int(np.count_nonzero(np.min(margins, axis=1) > 0.0)),
    }


class Observation:
    def __init__(self, visual, saved=None):
        self.cam = Reader(visual()) if saved is None else None
        self.saved = saved
        self.data = {}
        self.reads = {}

    def capture(self, q, t, masked=False):
        key = f"wrist_{t}"
        if self.cam:
            image = self.cam.read(q)
        else:
            image = self.saved[key]
        self.data[key] = image
        # A synthetic loss affects only the controller, not the archived sensor.
        result = locate(np.zeros_like(image) if masked else image)
        self.reads[t] = {"ms": t, "masked": masked, **result, "phase": phase(result)}
        return self.reads[t]

    def close(self):
        if self.cam:
            self.cam.close()


def pair(a, b, goal):
    if not (a and b and a["phase"] == b["phase"] == goal):
        return False
    return bool(np.linalg.norm(np.subtract(a["center_mm"], b["center_mm"])) < 1.0)


def perform(delayed=False, saved=None, *, blind_until=None, mu=0.75):
    if blind_until is None:
        blind_until = HOLD if delayed else 0
    m = model(wrist=True, mu=mu)
    refs, path = plan(m)
    gaze(path)
    n = round(0.001 / m.opt.timestep)
    start = OPEN * n
    # Withhold the hand sequence starting at the grip. After the first gate
    # allow release and closure, but keep the right fist closed by default.
    commands = np.repeat(refs[:1], len(refs), axis=0)
    closed = refs.copy()
    closed[start:] = refs[start]
    obs = Observation(lambda: model(True, wrist=True, mu=mu), saved)
    decisions = {"release": False, "open_ms": None, "verified_ms": None}
    rig = m.body(RIG).id
    rig_contacts = 0

    def action(q, t):
        measurement = obs.capture(q, t, CHECKS[0] <= t <= blind_until)
        if t == 1160:
            if not pair(obs.reads[1020], measurement, "pinch"):
                raise ValueError("No reliable wrist view. Withhold release.")
            decisions["release"] = True
            np.testing.assert_array_equal(
                closed[: (t + LEAD) * n], commands[: (t + LEAD) * n]
            )
            return LEAD * n, closed[(t + LEAD) * n :]
        if (
            t in CHECKS
            and decisions["open_ms"] is None
            and pair(obs.reads.get(t - 60), measurement, "palm")
        ):
            open_ms = max(OPEN, t + LEAD)
            decisions.update(open_ms=open_ms, verified_ms=t)
            return (open_ms - t) * n, refs[start : len(refs) - (open_ms - OPEN) * n]

    def monitor(i, d):
        nonlocal rig_contacts
        if d.ncon and np.any(m.geom_bodyid[d.contact.geom] == rig):
            rig_contacts += 1

    try:
        gate = {t * n: lambda q, t=t: action(q, t) for t in SHOW}
        trial = simulate(
            m, ("token",), initial(), commands, path, guard=gate, monitor=monitor
        )
    finally:
        obs.close()
    stats, extra = analyze(m, trial)
    errors = []
    for t, h in obs.reads.items():
        if h["accepted"]:
            err = float(np.linalg.norm(extra["local_mm"][t * n] - h["center_mm"]))
            h["audit_mm"] = err
            errors.append(err)
    view = offscreen(m, trial["qpos"])
    if decisions["open_ms"] is None:
        np.testing.assert_array_equal(trial["ctrl"][:, :22], closed)
    else:
        k = decisions["open_ms"] * n
        np.testing.assert_array_equal(trial["ctrl"][:k, :22], closed[:k])
        np.testing.assert_array_equal(
            trial["ctrl"][k:, :22], refs[start : start + len(refs) - k]
        )
    stats.update(
        camera=spec(m),
        head_audit=view,
        rig_contact_steps=rig_contacts,
        delay_floor_ms=LEAD,
        measurements=len(errors),
        masked=sum(h["masked"] for h in obs.reads.values()),
        decisions=decisions,
        median_error_mm=float(np.median(errors)),
        max_error_mm=max(errors),
        wrist=list(obs.reads.values()),
    )
    stats["passed"] &= bool(
        view["outside_both"] == view["checked_ms"]
        and not rig_contacts
        and decisions["release"]
        and decisions["open_ms"] is not None
        and max(errors) < 1.5
        and len(errors) + stats["masked"] >= len(SHOW) - 2
    )
    extra.update(obs.data)
    return trial, stats, extra


def record(*, check=False, delayed=False, saved=False):
    require_alignment(fresh=not (check or saved))
    name = NAMES[int(delayed)]
    path = OUT / (name + ".npz")
    src = np.load(path) if saved or check else None
    try:
        trial, stats, extra = perform(delayed, src)
    finally:
        if src is not None:
            src.close()
    print({k: v for k, v in stats.items() if k != "wrist"}, flush=True)
    return archive(name, model(True, wrist=True), trial, stats, extra, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--saved", action="store_true")
    p.add_argument("--delayed", action="store_true")
    record(**vars(p.parse_args()))
