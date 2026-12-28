"""Close the gap between the hidden card and the thumb while the index keeps the visible card."""

import numpy as np
from poker_hold import CACHE, coords, orient, parser, score, search


def pinch(s, r, Z, o):
    stats = score(s, r, Z, o)
    t = round(0.002 / float(Z["dt"]))
    when = np.array([-27, -17, -9, -1]) * t
    z = s[:, when - 1]
    p = r[:, when, 19:28].reshape(len(s), -1, 3, 3)
    mid, _axes, pts = coords(z)
    a = orient(z[..., 26:30], np.eye(3))
    b = orient(z[..., 33:37], np.eye(3))
    red = (p - z[:, :, None, 23:26]) @ a.swapaxes(-2, -1) * 1.0e3
    black = (p - z[:, :, None, 30:33]) @ b.swapaxes(-2, -1) * 1.0e3

    def norm(v, w, den):
        return np.log1p(np.sum(((v - w) / den) ** 2, axis=-1))

    def term(a):
        return 0.41 * a.mean(1) + 0.59 * a[:, -1]

    gap = norm(red[:, :, 0], [-34.0, -20.0, -6.0], [16.0, 16.0, 6.0])
    pad = norm(red[:, :, 2], [-32.0, -21.0, 7.0], [14.0, 16.0, 5.0])
    align = norm(black[:, :, 2] - black[:, :, 0], [0.0, -14.0, -3.0], [11.0, 9.0, 12.0])
    loss = term(gap + 0.53 * pad + 0.31 * align)
    stats[:, 0] += o.gap * loss + 0.38 * term(
        np.log1p(np.maximum(np.abs(pts[:, :, :2, 1]).max(2) - 29.0, 0.0) / 4.0)
    )
    stats[:, 0] += 0.48 * term(
        np.log1p(np.maximum(pts[:, :, :2, 2].max(2) + 1.0, 0.0) / 3.0)
    )
    stats[:, 0] += 0.29 * term(norm(mid, [-9.0, -18.0, -50.0], [13.0, 10.0, 15.0]))
    stats[:, 0] += o.stay * np.log1p(stats[:, 10] / 1.2)
    stats[:, 11:14] = np.column_stack([red[:, -1, 0, 2], red[:, -1, 2, 2], loss])
    return stats


if __name__ == "__main__":
    ap = parser()
    ap.set_defaults(
        source=CACHE / "hold611.npz",
        length=342,
        cut=188,
        knots=[29, 68, 107],
        sigma=0.62,
        thumb=1.28,
        depth=0.7,
        seed=621,
    )
    ap.add_argument("--gap", type=float, default=0.85)
    ap.add_argument("--stay", type=float, default=0.22)
    search(ap.parse_args(), pinch)
