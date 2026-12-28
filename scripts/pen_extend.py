"""Run an extended sequence on the same marked pen from the same pregrasp.

The first five turns are exactly the gated edge policy. Subsequent decisions
continue the shared turn head with the last in-distribution period index.
"""

import numpy as np
from pen_balance import early
from pen_policy import (
    ENC_TIMES,
    FRAME_TIMES,
    GATES,
    JOINT_LAGS,
    LAGS,
    PERIOD,
    SETTLE,
    Attempt,
    motion,
    run_net,
    turn_obs,
)


def gates(n):
    if n < 5:
        raise ValueError("This sequence must include all five trained turns")
    extra = SETTLE + np.arange(5, n) * PERIOD
    frames = np.r_[FRAME_TIMES, (extra[:, None] - LAGS).ravel()]
    enc = np.r_[ENC_TIMES, (extra[:, None] - JOINT_LAGS).ravel()]
    return np.r_[0, SETTLE + np.arange(n + 1) * PERIOD], frames, enc


def advance(agent, net, t, n, policy=None):
    if t < GATES[-1]:
        return agent.step(t)
    if t == SETTLE + n * PERIOD:
        return net["rest"].copy()
    p = np.stack([agent.rgb_points[j] for j in t - LAGS])[None]
    q = np.stack([agent.encoder[j] for j in t - JOINT_LAGS])[None]
    h = turn_obs(net, np.array([agent.next_memory]), p, q, 4)
    if policy is None:
        u = run_net(net, "turn", h)
    else:
        u = run_net(policy, "steady", h)
    return motion(net, "turn", u)[0]


def replay(net, probe, n, early_pixels, early_encoders, pixels, encoders, policy=None):
    memory = early(probe, early_pixels, early_encoders)
    a = Attempt(net, memory)
    g, p, q = gates(n)
    i = j = 0
    out = []
    for t in g:
        while i < len(p) and (not i or p[i] + 20 <= t):
            a.rgb_points[p[i]] = pixels[i]
            i += 1
        while j < len(q) and q[j] <= t:
            a.joint(q[j], encoders[j])
            j += 1
        out.append(advance(a, net, t, n, policy))
    assert len(p) == i and len(q) == j
    return np.vstack(out), memory, a.next_memory
