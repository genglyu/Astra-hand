"""Causal seven-decision policy, conditioned on a measured object response.

Only NumPy, camera marker fits, encoders and commands. The first probe is
shared by all pens. No contact, simulator state or privileged release event.
"""

import numpy as np
from pen_again import before_turn, from_stop
from pen_policy import (
    FRAME_TIMES,
    GATES,
    JOINT_LAGS,
    LAGS,
    PERIOD,
    SAMPLE,
    SETTLE,
    first_obs,
    held_obs,
    motion,
    read_camera,
    run_net,
    turn_obs,
)
from pen_response import CENTER, FRAMES, SAMPLES, SCALE, pre, update

PHOTOS = np.r_[FRAME_TIMES, GATES[-1] - LAGS]
READINGS = np.unique(np.r_[SAMPLES, (GATES[3:, None] - JOINT_LAGS).ravel()])


def augment(obs, desc):
    raw = np.clip((desc - CENTER) / SCALE, -2.0, 2.0)
    v = raw[:, [0, 2, 3]]
    return np.column_stack([obs, 0.45 * v, 0.25 * v * raw[:, 1:2]])


def init(net, d, p, q, again):
    if again:
        initial = np.zeros((len(d), 10))
        initial[:, 0] = d[:, 1] / 14.0
        obs = from_stop(net, d[:, 1], p, q)
    else:
        initial, obs = held_obs(net, p, q, d[:, 1])
    return initial, augment(obs, d)


def entry(net, d, initial, p, q, again):
    h = (
        before_turn(net, d[:, 1], p, q)
        if again
        else first_obs(net, initial, d[:, 1], p, q)
    )
    return augment(h, d)


def turn(net, d, p, q, k):
    return augment(turn_obs(net, d[:, 1], p, q, min(k, 4)), d)


def begin(net, p, e):
    d = pre(net, p, e)
    missing = np.isfinite(p).all((2, 3)).sum(1) < 2
    return np.where(missing[:, None], CENTER, d)


def revise(net, p, e, u, d):
    a = update(net, p, e, u, d)
    complete = np.isfinite(p).all((2, 3)).sum(1) >= 5
    return np.where(complete[:, None], a, d)


def frame(im, extracted=False):
    if im is None:
        return np.full((2, 2), np.nan)
    p = np.asarray(im, dtype=float) if extracted else read_camera(im)
    if p.shape != (2, 2):
        raise ValueError("Two projected ring endpoints expected")
    return p if np.isfinite(p).all() else np.full((2, 2), np.nan)


def joints(q, size):
    q = np.asarray(q, dtype=float)
    if q.shape != size or not np.isfinite(q).all():
        raise ValueError("Missing joint angles")
    return q


class Controller:
    """Call probe once after an 80 ms hold, and step at every gate.

    Construct another instance with memory set to the four outputs of the
    first attempt after braking. The hand and object must remain in place.
    """

    def __init__(self, net, memory=None, mode="full"):
        self.net = net
        self.again = memory is not None
        self.mode = mode
        self.d = None if memory is None else joints(memory, (4,))[None].copy()
        if self.again and mode == "forget":
            self.d = CENTER[None].copy()
        self.blocks = []
        self.p = {}
        self.q = {}

    def probe(self, images, e, *, extracted=False):
        if self.again or self.d is not None or len(images) != 3:
            raise ValueError("Probe once per placement")
        p = np.stack([frame(im, extracted) for im in images])
        self.d = begin(self.net, p[None], joints(e, (11, 22))[None])
        self._limit()
        return self.d[0].copy()

    def _limit(self):
        if self.mode == "offset_only":
            self.d[:, [0, 2, 3]] = CENTER[[0, 2, 3]]

    def image(self, t, im, *, extracted=False):
        self.p[int(t)] = frame(im, extracted)

    def joint(self, t, q):
        self.q[int(t)] = joints(q, (22,)).copy()

    def step(self, t):
        net = self.net
        if (
            self.d is None
            or len(self.blocks) >= len(GATES)
            or GATES[len(self.blocks)] != t
        ):
            raise ValueError("Incorrect phase or missing probe")

        def images(times):
            if t and max(times) > t - 20:
                raise ValueError("Future frame")
            return np.stack([self.p.get(i, np.full((2, 2), np.nan)) for i in times])[
                None
            ]

        def enc(times):
            if max(times) > t:
                raise ValueError("Future joint sample")
            return np.stack([self.q[i] for i in times])[None]

        if not t:
            self.initial, h = init(
                net, self.d, images([0])[:, 0], enc([0])[:, 0], self.again
            )
            part = head = "move" if self.again else "grip"
        elif t == SETTLE:
            h = entry(
                net, self.d, self.initial, images(SAMPLE), enc([t])[:, 0], self.again
            )
            part = head = "again" if self.again else "enter"
        else:
            k = (t - SETTLE) // PERIOD
            if k == 1 and not self.again:
                self.d = revise(
                    net,
                    images(FRAMES),
                    enc(SAMPLES),
                    np.vstack(self.blocks)[None],
                    self.d,
                )
                self._limit()
            h = turn(net, self.d, images(t - LAGS), enc(t - JOINT_LAGS), k)
            part = "brake" if k == 5 else "turn"
            head = "follow" if k == 1 and not self.again else part
        action = motion(net, part, run_net(net, head, h))[0]
        self.blocks.append(action)
        return action


def replay(
    net,
    images,
    q,
    pre_images=None,
    pre_angles=None,
    memory=None,
    mode="full",
    *,
    extracted=False,
):
    c = Controller(net, memory, mode)
    if memory is None:
        c.probe(pre_images, pre_angles, extracted=extracted)
    start = c.d[0].copy()
    i = j = 0
    for t in GATES:
        while i < len(PHOTOS) and (not i or PHOTOS[i] + 20 <= t):
            c.image(PHOTOS[i], images[i], extracted=extracted)
            i += 1
        while j < len(READINGS) and READINGS[j] <= t:
            c.joint(READINGS[j], q[j])
            j += 1
        c.step(t)
    if i != len(images) or j != len(q):
        raise ValueError("Wrong observation count")
    return np.vstack(c.blocks), start, c.d[0].copy()
