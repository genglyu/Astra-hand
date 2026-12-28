"""Separate the two faces while maintaining both pinches."""

import numpy as np
import snap_search as search
from spin import HIGH, LOW, SPEED


def shape(p, v, ms):
    t = np.arange(0, ms, 2)[None, :, None]
    u = np.tile(v, (len(p), len(t[0]), 1))
    p = p[:, None, :]
    rise = np.clip((t + 6) / 15.0, 0.0, 1.0)
    retract = np.clip((t - 32.0 - p[:, :, 1:2] * 10.0) / 27.0, 0.0, 1.0)
    late = np.clip((t - 69.0 - p[:, :, 2:3] * 16.0) / 32.0, 0.0, 1.0)
    index = np.clip((t - p[:, :, 0:1] * 6.0 + 5.0) / 10.0, 0.0, 1.0) * np.clip(
        (52.0 + p[:, :, 3:4] * 14.0 - t) / 20.0, 0.0, 1.0
    )
    catch = np.clip((t - 38.0 - p[:, :, 3:4] * 14.0) / 19.0, 0.0, 1.0)
    u[:, :, :5] += rise * (
        [-0.017, -0.005, 0.008, 0.01, 0.0]
        + p[:, :, 4:9] * [0.024, 0.034, 0.045, 0.037, 0.057]
    ) + late * p[:, :, 9:14] * [0.028, 0.034, 0.06, 0.046, 0.058]
    u[:, :, 5:9] += index * (
        [-0.08, 0.0, 0.01, 0.02] + p[:, :, 14:18] * [0.045, 0.055, 0.10, 0.18]
    ) + catch * (
        [0.06, -0.01, -0.07, -0.08] + p[:, :, 18:22] * [0.095, 0.06, 0.13, 0.16]
    )
    slide = rise * (
        [-0.008, 0.10, 0.21, 0.41] + p[:, :, 22:26] * [0.092, 0.105, 0.14, 0.28]
    )
    turn = [0.46, 0.10, 0.23, 0.39] + p[:, :, 26:30] * [0.27, 0.12, 0.22, 0.29]
    u[:, :, 9:13] += (
        slide * (1 - retract)
        + retract * turn
        + late * p[:, :, 30:34] * [0.21, 0.09, 0.17, 0.23]
    )
    return np.clip(u, LOW, HIGH)


def quality(s, r, R, c, opt):
    t = round(0.002 / opt.dt)
    z = s[:, t - 1 :: t]
    x, n, y, v = search.split(z, R, c)
    w, h = opt.width * 0.5, opt.height * 0.5
    speed = (np.abs(s[:, :, 37:59]).max(1) / SPEED).max(1)
    overlap = -r[:, :, 0].min(1) * 1000.0
    between = -r[:, :, -1].min(1) * 1000.0
    signal = r[:, :, 1:19:3]
    power = signal.max((1, 2))
    portion = (signal[:, -18 * t :, :] > 0.02).mean(1)
    contact = signal[:, -18 * t :, :].mean(1)
    red, black, support = portion[:, 2], portion[:, 4], portion[:, 3]
    control = (
        4.0 * np.maximum(speed - 0.955, 0.0)
        + 3.0 * np.maximum(between - 0.23, 0.0)
        + 1.0 * np.maximum(overlap - 0.66, 0.0)
        + 0.027 * np.maximum(power - 14.0, 0.0)
    )

    def norm(A, B, r):
        return np.log1p(np.sum(((A - B) / r) ** 2, axis=-1))

    arm = np.einsum("bti,bti->bt", x - y, v)
    heading = (n * v).sum(2)
    turn = np.degrees(np.arccos(np.clip(heading[:, -1], -1.0, 1.0)))
    reach = np.linalg.norm(x - y, axis=-1)
    typical = 0.2 * norm(y, [w, h, 0.0], [12.0, 16.0, 16.0]).mean(1)
    target = [-10, h - 13, opt.depth]
    position = norm(x, target, [20.0, 23.0, 21.0]) + 1.20 * norm(
        y, [w + 2, h, 2], [17.0, 17.0, 18.0]
    )
    orient = norm(v, [0.13, 0.0, 1.0], [0.47, 0.46, 0.55]) + 0.7 * norm(
        n, [-0.87, -0.22, 0.1], [0.6, 0.65, 0.54]
    )
    loss = (
        1.3 * position[:, -1]
        + 0.32 * position[:, -18:].mean(1)
        + orient[:, -1]
        + typical
        + control
        + 0.56 * np.maximum(heading[:, -1], 0.0)
        + 0.034 * np.maximum(arm[:, -1] + 3.0, 0.0)
        + 0.17 * np.log1p(np.linalg.norm(z[:, -1, 59:62], axis=1) * 3.0)
        + 0.24 * np.log1p(np.linalg.norm(z[:, -1, 65:68], axis=1) * 4.0)
    )
    loss += (
        1.07 * (1 - red)
        + 1.8 * (1 - black)
        + 1.14 * (1 - support)
        + 0.48 * portion[:, 1]
        + 0.2 * portion[:, 5]
    )
    loss += 0.47 * np.maximum(0.0, w - reach[:, -1]) / w + 0.08 * np.maximum(
        0, contact.max(1) - 5.0
    )
    return np.column_stack(
        [
            loss,
            turn,
            speed,
            overlap,
            between,
            x[:, -1],
            y[:, -1],
            n[:, -1],
            v[:, -1],
            contact,
            power,
            portion,
        ]
    )


if __name__ == "__main__":
    search.CACHE.mkdir(exist_ok=True, parents=True)
    opt = search.parser().parse_args()
    search.train(opt, quality, shape)
