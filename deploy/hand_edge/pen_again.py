"""Feedback to start another five-turn attempt directly from the end of braking."""

import numpy as np
from pen_policy import (
    GATES,
    JOINT_LAGS,
    LAGS,
    PERIOD,
    SAMPLE,
    SETTLE,
    USED,
    first_obs,
    motion,
    run_net,
    turn_obs,
)


def from_stop(net, memory, p, q):
    n = len(memory)
    p = p.reshape(n, 4)
    valid = np.isfinite(p).all(1)
    prior = net["brake_points"] + memory[:, None] * net["brake_shift"]
    delta = np.where(valid[:, None], (p - prior) / 10, 0.0)
    joints = (q[:, USED] - net["brake_q"]) / np.array(
        [0.03, 0.02, 0.05, 0.02, 0.03, 0.03, 0.02, 0.05, 0.03]
    )
    return np.column_stack(
        [
            memory / 14.0,
            0.23 * np.clip(delta, -2, 2),
            0.21 * np.clip(joints, -2, 2),
            0.28 * (valid - 1.0),
        ]
    )


def before_turn(net, memory, p, q):
    h = np.zeros((len(memory), 10))
    h[:, 0] = memory / 14.0
    return first_obs(net, h, memory, p, q)


AGAIN_FRAMES = np.r_[-20, SAMPLE, (GATES[2:6, None] - LAGS).ravel()]
AGAIN_ENC = np.r_[0, SETTLE, (GATES[2:6, None] - JOINT_LAGS).ravel()]


class Again:
    def __init__(self, net, resume, previous):
        self.net = net
        self.resume = resume
        self.mem = np.array([previous if previous is not None else 0.0])
        self.points = {}
        self.joints = {}
        self.i = 0

    def step(self, t):
        if GATES[self.i] != t:
            raise ValueError("Incorrect phase")
        self.i += 1

        def cam(times):
            times = np.atleast_1d(times)
            if np.any(times + 20 > t):
                raise ValueError("Exposure not available")
            return np.stack(
                [self.points.get(j, np.full((2, 2), np.nan)) for j in times]
            )[None]

        def joint(times):
            times = np.atleast_1d(times)
            if np.any(times > t):
                raise ValueError("Encoder not available")
            return np.stack([self.joints[j] for j in times])[None]

        if t == 0:
            obs = from_stop(self.resume, self.mem, cam(-20), joint(0)[:, 0])
            return motion(self.resume, "move", run_net(self.resume, "move", obs))[0]
        if t == SETTLE:
            obs = before_turn(self.net, self.mem, cam(SAMPLE), joint(t)[:, 0])
            return motion(self.resume, "again", run_net(self.resume, "again", obs))[0]
        if t < GATES[-1]:
            k = (t - SETTLE) // PERIOD
            obs = turn_obs(self.net, self.mem, cam(t - LAGS), joint(t - JOINT_LAGS), k)
            action = (
                run_net(self.resume, "second", obs)
                if k == 1 and "second_layers" in self.resume
                else run_net(self.net, "turn", obs)
            )
            return motion(self.net, "turn", action)[0]
        return self.net["rest"].copy()


def replay(net, resume, pixels, q, previous):
    a = Again(net, resume, previous)
    i = j = 0
    commands = []
    for t in GATES:
        while i < len(AGAIN_FRAMES) and AGAIN_FRAMES[i] + 20 <= t:
            a.points[AGAIN_FRAMES[i]] = pixels[i]
            i += 1
        while j < len(AGAIN_ENC) and AGAIN_ENC[j] <= t:
            a.joints[AGAIN_ENC[j]] = q[j]
            j += 1
        commands.append(a.step(t))
    assert i == len(pixels) and j == len(q)
    return np.vstack(commands)
