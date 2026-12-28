"""Timestamp-aware edge controller for a missed frame. No simulator imports."""

import numpy as np
from pen_policy import FRAME_TIMES, GATES, SETTLE, USED, Attempt, run_net

PAST = np.array([180, 140, 100, 60])
LATE = np.r_[0, FRAME_TIMES[1:] - 40]


def vector(p, q):
    n = len(p)
    valid = np.isfinite(p).all((2, 3))
    joint = q[:, :, USED]
    return np.column_stack([p.reshape(n, -1), valid, joint.reshape(n, -1)])


def predict(weights, key, p, q):
    h = vector(p, q)
    x = np.clip(
        np.nan_to_num((h - weights[key + "_mean"]) / weights[key + "_scale"]), -5.0, 5.0
    )
    out = run_net(weights, key, x) * weights[key + "_ystd"] + weights[key + "_ymean"]
    ok = np.isfinite(p).all((2, 3))
    return np.where((ok.sum(1) >= 2)[:, None, None], out.reshape(-1, 2, 2), np.nan)


def upper_slot(net, q):
    if "upper_permutation" not in net:
        return False
    return bool(np.linalg.norm(net["upper_start"] - q) < np.linalg.norm(net["q0"] - q))


class Driver:
    """One timestamped attempt. Real times are always exposure times, in ms."""

    def __init__(self, net, prior=None, mode="nominal", forecast=None):
        self.net = net
        self.previous = prior
        self.mode = mode
        self.forecast = forecast
        self.exposures = {}
        self.readings = {}
        self.estimates = {}

    def image(self, t, px):
        self.exposures[int(t)] = px.copy()

    def joint(self, t, q):
        self.readings[int(t)] = q.copy()

    def step(self, t):
        if t == 0:
            self.upper = upper_slot(self.net, self.readings[0])
            if self.upper:
                policy = {k[3:]: v for k, v in self.net.items() if k.startswith("up_")}
                self.idx = self.net["upper_permutation"]
                self.offset = self.net["upper_offset"]
            else:
                policy = self.net
            self.agent = Attempt(policy, self.previous)
        a = self.agent
        delay = 20 if self.mode == "nominal" else 60
        for ms, raw in self.exposures.items():
            if ms and ms + delay > t:
                raise ValueError("Unarrived exposure")
            label = ms + 40 if ms and self.mode == "stale" else ms
            a.rgb_points[label] = raw
        for ms, q in self.readings.items():
            if ms > t:
                raise ValueError("Unarrived encoder sample")
            if ms not in a.encoder:
                a.joint(ms, q[self.idx] + self.offset if self.upper else q)
        if t and t < GATES[-1] and self.mode == "forecast":
            key = "catch" if t == SETTLE else "cycle"
            p = np.stack([self.exposures[t - i] for i in PAST])
            q = np.stack([a.encoder[t - 60], a.encoder[t]])
            estimate = predict(self.forecast, key, p[None], q[None])[0]
            self.estimates[t - 20] = estimate
            a.rgb_points[t - 20] = estimate
        u = a.step(t)
        return (u - self.offset)[:, self.idx] if self.upper else u
