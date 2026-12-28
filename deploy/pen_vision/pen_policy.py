"""Causal NumPy policy for a marked pen. No simulator or force channel.

Angles and motor targets are radians. A camera sample consists of the two
outer band observations (pixels) from spin_camera.feature or all NaNs.
Batched methods always put independent trials on axis 0.
"""

import numpy as np

N = 22
USED = np.array([13, 14, 15, 16, 17, 18, 19, 20, 21])
OPP = np.array([13, 18, 14, 19, 17])
SAMPLE = np.array([140, 180, 220])
PERIOD = 480
SETTLE = 240


def run_net(net, key, x):
    for j in range(int(net[key + "_layers"])):
        x = x @ net[f"{key}_w{j}"] + net[f"{key}_b{j}"]
        if j + 1 < int(net[key + "_layers"]):
            x = np.tanh(x)
    return x


def initial_obs(net, pixel, enc, memory):
    # A linear camera calibration only covers the initial hand workspace.
    x = pixel.reshape(-1, 4)
    ok = np.isfinite(x).all(1) & (abs(x - net["pix_mu"]).max(1) < 32.0)
    x = np.where(ok[:, None], x, net["pix_mu"])
    k = (x - net["pix_mu"]) @ net["pix_reg"] + net["xyz_mu"]
    c = k[:, :3] + memory[:, None] * k[:, 3:]
    f = enc - net["q0"]
    h = np.column_stack(
        [
            (c[:, 0] - 13) / 14,
            (c[:, 2] - 149) / 3,
            (c[:, 1] + 24.7) / 0.7,
            (k[:, 5] + 0.179) / 0.04,
            k[:, 4] / 0.025,
            f[:, [13, 18]] / 0.04,
            f[:, [14, 19]] / 0.012,
            f[:, 17] / 0.016 - 0.5,
        ]
    )
    h[:, 1:] *= 0.12
    return h


def first_obs(net, initial, memory, pixels, enc):
    # Compare observed projections to the expected balanced pose using
    # the current estimate from earlier attempts. No contact state.
    p = pixels.reshape(-1, 3, 4)
    zero = net["rest_px"] + memory[:, None] * net["rest_shift"]
    diff = (p - zero[:, None]) / np.array([11.0, 12.0, 11.0, 12.0])
    good = np.isfinite(diff).all(2)
    diff = np.where(good[:, :, None], np.clip(diff, -3, 3), 0.0)
    stat = (enc[:, USED] - net["rest_enc"]) / np.array(
        [0.025, 0.015, 0.04, 0.03, 0.018, 0.025, 0.015, 0.04, 0.03]
    )
    return np.column_stack(
        [
            initial,
            memory / 14,
            diff.reshape(len(p), 12),
            0.4 * (good - 1.0),
            np.clip(stat, -2, 2) * 0.6,
        ]
    )


def motion(net, name, z):
    basis = net[name + "_basis"]
    delta = (z @ basis.reshape(len(basis), -1)).reshape((-1, *basis.shape[1:]))
    return np.clip(net[name + "_base"] + delta, net["min_u"], net["max_u"])


def linear_calibration(net, name, x):
    return net[name + "_mean"] + x @ net[name + "_reg"]


# All samples have arrived before the second turn. At each boundary,
# the camera exposure precedes use by at least 20 ms.
HISTORY = np.r_[0, 60:461:40]
TRACKED = np.array([13, 14, 15, 18, 19, 20])


def history(pixels, enc, commands, memory):
    """Causal response to the first 460 ms of a scored attempt.

    pixels (n,h,2,2) and enc (n,h,22) are measured at HISTORY.
    commands are the actual joint targets sent from the start.
    """
    x = pixels.reshape(len(enc), len(HISTORY), 4)
    ok = np.isfinite(x).all(axis=2)
    seen = np.where(ok[:, :, None], x, np.nan)
    joint = enc[:, :, TRACKED].reshape(len(enc), -1)
    issued = commands[:, np.maximum(0, HISTORY // 2 - 1)][:, :, TRACKED]
    return np.column_stack(
        [seen.reshape(len(enc), -1), ok, joint, issued.reshape(len(enc), -1), memory]
    )


def remember(net, pixels, enc, commands, memory, first, held=False):
    """Update a single signed balance estimate, only from measured history."""
    x = history(pixels, enc, commands, memory)
    name = ("held_" if held else "") + ("infer" if first else "refine")
    h = np.nan_to_num((x - net[name + "_mean"]) / net[name + "_scale"])
    correction = run_net(net, name, np.clip(h, -4.0, 4.0))[:, 0]
    tracked = np.isfinite(pixels).all(axis=(-1, -2))
    enough = (tracked[:, HISTORY >= 100].sum(1) >= 3) & tracked[:, HISTORY >= 180].any(
        1
    )
    next_estimate = np.clip(memory + correction * (12.0 if first else 2.0), -17.8, 17.8)
    # A long blackout must not produce a confident update from imputed pixels.
    return np.where(enough, next_estimate, memory)


LAGS = np.array([140, 100, 60, 20])
JOINT_LAGS = np.array([60, 0])


def turn_obs(net, memory, pixels, enc, k):
    """At the end of turn k use four delayed images and two encoder samples."""
    h = memory / 14.0
    pred = net["cy_center"] + memory[:, None, None] * net["cy_shift"]
    diff = (pixels.reshape(len(h), len(LAGS), 4) - pred) / 12.0
    mask = np.isfinite(diff).all(2)
    pix = np.where(mask[:, :, None], np.clip(diff, -2.5, 2.5), 0.0)
    scales = [0.033, 0.018, 0.055, 0.038, 0.020, 0.033, 0.018, 0.055, 0.038]
    err = (enc[:, :, USED] - net["cy_q"]) / scales
    return np.column_stack(
        [
            h,
            h * h - 0.5,
            np.full(len(h), (k - 3.0) * 0.25),
            np.full(len(h), 0.5 * (k == 1)),
            pix.reshape(len(h), -1),
            (mask - 1.0) * 0.3,
            np.clip(err, -3.0, 3.0).reshape(len(h), -1) * 0.32,
        ]
    )


GATES = np.r_[0, SETTLE + PERIOD * np.arange(6)]
END = int(GATES[-1] + 720)
FRAME_TIMES = np.unique(np.r_[HISTORY, SAMPLE, (GATES[2:6, None] - LAGS).ravel()])
ENC_TIMES = np.unique(np.r_[HISTORY, SETTLE, (GATES[2:6, None] - JOINT_LAGS).ravel()])


def read_camera(rgb):
    """Extract pixel endpoints. Reject malformed, occluded or ambiguous views."""
    from spin_camera import feature

    fit = feature(rgb)
    return np.full((2, 2), np.nan) if fit is None else fit


class Attempt:
    """One scored release. Supply observations at FRAME_TIMES and ENC_TIMES (ms).

    The t=0 image is available before release. Other frames arrive 20 ms after
    exposure. New objects start with memory=None, never carry a prior across pens.
    """

    def __init__(self, net, memory=None):
        self.net = net
        self.fresh = memory is None
        self.memory = np.array([0.0 if self.fresh else float(memory)])
        self.rgb_points = {}
        self.encoder = {}
        self.commands = []
        self.next_memory = None

    def image(self, t, rgb):
        self.rgb_points[int(t)] = read_camera(rgb)

    def joint(self, t, q):
        q = np.asarray(q, dtype=np.float64)
        if q.shape != (N,) or not np.isfinite(q).all():
            raise ValueError("Expected 22 finite joint angles in radians")
        self.encoder[int(t)] = q.copy()

    def step(self, t):
        """Return the next block of joint targets at 500 Hz."""
        t = int(t)
        if len(self.commands) >= len(GATES) or GATES[len(self.commands)] != t:
            raise ValueError("Out of order policy step")
        net = self.net
        memory = self.memory

        def camera(times):
            if t and max(times) > t - 20:
                raise ValueError("Frame has not arrived")
            return np.stack(
                [self.rgb_points.get(int(i), np.full((2, 2), np.nan)) for i in times]
            )[None]

        def joints(times):
            if max(times) > t:
                raise ValueError("Encoder sample has not arrived")
            return np.stack([self.encoder[int(i)] for i in times])[None]

        if t == 0:
            q = joints([0])[:, 0]
            self.held = bool("grip_epoch" in net and q[0, 19] - q[0, 14] < 0.170)
            if self.held:
                self.initial, obs = held_obs(net, camera([0]), q, memory)
                part = "grip"
            else:
                obs = self.initial = initial_obs(net, camera([0]), q, memory)
                part = "catch"
        elif t == SETTLE:
            obs = first_obs(
                net, self.initial, memory, camera(SAMPLE), joints([t])[:, 0]
            )
            part = "enter" if self.held else "first"
        elif t < GATES[-1]:
            if self.next_memory is None:
                self.next_memory = float(
                    remember(
                        net,
                        camera(HISTORY),
                        joints(HISTORY),
                        np.vstack(self.commands)[None],
                        memory,
                        self.fresh,
                        self.held,
                    )[0]
                )
            # The 460 ms history has arrived by the second revolution. Apply the
            # new estimate immediately, and retain it for the next attempt.
            obs = turn_obs(
                net,
                np.array([self.next_memory]),
                camera(t - LAGS),
                joints(t - JOINT_LAGS),
                (t - SETTLE) // PERIOD,
            )
            part = "turn"
        else:
            part = "rest"
        head = (
            "follow"
            if self.held and t == SETTLE + PERIOD and "follow_layers" in net
            else part
        )
        u = (
            net["rest"].copy()
            if part == "rest"
            else motion(net, part, run_net(net, head, obs))[0]
        )
        self.commands.append(u)
        return u


def held_obs(net, pixel, enc, memory):
    """Grasp already closed at takeover, identified by the measured finger gap."""
    h = initial_obs(net, pixel, enc, memory)
    h[:, 1] += 0.25
    h[:, 7:9] -= [0.245, -0.24]
    p = pixel.reshape(-1, 4)
    p = np.where(np.isfinite(p), p, net["rest_px"])
    delta = np.clip((p - net["rest_px"]) / [10.0, 12.0, 10.0, 12.0], -2.0, 2.0)
    side = (enc[:, 19] - enc[:, 14] - 0.152) / 0.006
    return h, np.column_stack(
        [h, memory / 14.0, delta * 0.24, np.clip(side, -2.0, 2.0) * 0.14]
    )
