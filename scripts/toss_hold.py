"""Correct the pen's return from two further delayed monocular observations."""

import numpy as np
from pen_policy import run_net
from toss_policy import FINGERS, GATE, LEN, READY

TOUCH = 160
FOLLOW = 320
AFTER = np.array([100, 140, 260, 300])
TIMES = np.array([-20, 20, 60, *AFTER])


def cue(net, first, current, p, q):
    # Relative images remove the constant part of a camera mounting error.
    # If a recent frame is missing, preserve the flag rather than re-date an old one.
    n = len(q)
    first = first.reshape(n, 4)
    current = current.reshape(n, 4)
    base = net["center"][None]
    ref = np.where(
        np.isfinite(first), first, np.where(np.isfinite(current), current, base)
    )
    old = np.where(np.isfinite(current), current, ref)
    obs = p.reshape(n, 2, 4)
    good = np.isfinite(obs).all(2)
    delta = np.where(good[:, :, None], obs - ref[:, None], 0)
    vel = np.where(good.all(1)[:, None], delta[:, 1] - delta[:, 0], 0.0)
    joint = (q - READY)[:, np.r_[FINGERS, FINGERS + 2]]
    rel = (old - ref) / 8
    return np.column_stack(
        [
            np.clip((ref - base) / 20, -2, 2) * 0.36,
            np.clip(rel, -2, 2) * 0.4,
            np.clip(delta.reshape(n, -1) / 26, -2.5, 2.5),
            np.clip(vel / 10, -2, 2) * 0.66,
            0.38 * (good - 1.0),
            np.clip(joint / 0.12, -2, 2) * 0.24,
        ]
    )


def apply(net, base, coeff, head):
    basis = net[head + "_basis"]
    y = base + (coeff @ basis.reshape(len(basis), -1)).reshape(base.shape)
    return np.clip(y, net["min_u"], net["max_u"])


def update(net, base, head, first, current, p, q):
    obs = cue(net, first, current, p, q)
    return apply(net, base, run_net(net, head, obs), head)


def portion(cmd, start, end=LEN):
    return cmd[:, (start - GATE) // 2 : (end - GATE) // 2]


LAND_GATES = (0, GATE, TOUCH, FOLLOW)
FRAMES = ([-20], [20, 60], [100, 140], [260, 300])


class Landing:
    """Original 80 ms decision followed by 160 and 320 ms adjustments."""

    def __init__(self, net, mode="feedback"):
        from palm_runtime import Catch

        self.net = net
        self.motor = Catch(net)
        self.mode = mode
        self.tick = 0

    def target(self, t, frames, enc, *, extracted=False):
        if LAND_GATES[self.tick] != t or len(frames) != len(FRAMES[self.tick]):
            raise ValueError("Missing or misordered timed inputs")
        self.tick = (self.tick + 1) % 4
        m = self.motor
        if t == 0:
            u = m.lift(frames[0], enc, extracted=extracted)
            self.current = m.before.copy()
            return u
        if t == GATE:
            u, _ = m.receive(*frames, enc, extracted=extracted)
            self.plan = u[(TOUCH - GATE) // 2 :][None]
            return u[: (TOUCH - GATE) // 2]
        p = np.stack([m.points(frame, extracted) for frame in frames])
        q = m.joints(enc)
        if self.mode in ("mask", "joints"):
            p[:] = np.nan
        if self.mode == "mask":
            q = READY
        part = "touch" if t == TOUCH else "settle"
        if self.mode != "base":
            self.plan = update(
                self.net,
                self.plan,
                part,
                m.first[None],
                self.current[None],
                p[None],
                q[None],
            )
        if t == TOUCH:
            j = (FOLLOW - TOUCH) // 2
            u, self.plan = self.plan[0, :j], self.plan[:, j:]
            return u
        return self.plan[0]


def replay(net, images, encoders, mode="feedback", delay=False, *, extracted=False):
    controller = Landing(net, mode)
    blocks = [controller.motor.reset()]
    for frames, enc in zip(images, encoders, strict=True):
        k = 0
        for t, ts, q in zip(LAND_GATES, FRAMES, enc, strict=True):
            blocks.append(
                controller.target(t, frames[k : k + len(ts)], q, extracted=extracted)
            )
            k += len(ts)
        if k != len(frames):
            raise ValueError("Unexpected frame count")
    u = np.vstack(blocks)
    return np.vstack([np.tile(u[0], (3, 1)), u[:-3]]) if delay else u
