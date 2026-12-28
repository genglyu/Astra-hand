"""Reduce the transient flash near the spectator's lower sightline after the snap."""

import numpy as np
from poker_hold import coords, orient, parser, search
from poker_play import occlusion
from poker_robust import ROOT, performance, safe


def loss(s, r, Z, o):
    sc = performance(Z, s, r, None)
    t = round(0.001 / float(Z["dt"]))
    when = np.arange(t - 1, s.shape[1], t * 4)
    sub = s[:, when]
    z = sub[..., 1:37]
    ms = (when + 1) / t + o.cut
    _mid, _axes, _pts = coords(sub)
    edge, back = occlusion(z, Z["eye"], Z["size"])
    stable = ms >= max(o.cut + 34, o.limit)
    end = ms >= o.length - 52
    edge_end = edge[:, end].min(1)
    near = back[:, end].min(1)
    edge_min = edge[:, stable].min(1)
    depth = back[:, stable].min(1)
    behind = np.maximum(0.0, -back)
    miss = np.maximum(0.0, 0.25 - edge)
    norm = orient(z[..., 25:29], np.eye(3))[:, :, 2]
    unit = Z["eye"] - z[..., 22:25]
    cos = np.abs(np.sum(unit * norm, axis=2)) / np.linalg.norm(unit, axis=2)

    def delay(a):
        last = np.where(a, ms[None], o.cut).max(1)
        return last

    closed = delay((edge <= 0.0) | (back < 0))
    t0 = delay(edge <= 0.0)

    def barrier(x):
        return np.log1p(np.maximum(0.0, x))

    # A spectator can see edges even when the old face is close to edge-on.
    transient = 0.44 * barrier((miss + 0.1 * behind) / 2.0) + 0.26 * barrier(
        cos * 7.0 * np.minimum(1.0, miss / 12.0)
    )
    flash = (
        transient.mean(1) + 0.27 * transient.max(1) + 0.21 * np.sqrt(transient.var(1))
    )
    peak = r[:, :, 1:19:3].max((1, 2))
    penalty = safe(s, r)
    early = (
        0.29 * barrier(0.15 - edge_min)
        + 0.22 * barrier(0.05 - depth)
        + 0.78 * flash
        + 0.007 * barrier(closed - o.limit) * 5.0
        + 0.005 * np.maximum(closed - o.limit, 0.0)
        + 0.0026 * np.maximum(t0 - o.limit + 20.0, 0.0)
    )
    capture = barrier(2.7 - edge_end) + 0.36 * barrier(3.0 - near)
    dist = barrier(abs(sc[:, 3] - 90.0) - 1.5)
    cost = (
        0.65 * sc[:, 0]
        + o.visible * early
        + 0.29 * capture
        + 0.13 * dist
        + 0.14 * barrier(sc[:, 6] / 0.25)
        + 0.06 * barrier(peak - 12.0)
        + 0.15 * penalty
    )
    return np.column_stack(
        [
            cost,
            sc[:, 3],
            closed,
            t0,
            edge_min,
            depth,
            edge_end,
            near,
            sc[:, 6],
            sc[:, 1:3],
            flash,
            peak,
            penalty,
            (r[:, -t * 58 :, 1:19:3] > 0.005).mean(1),
        ]
    )


if __name__ == "__main__":
    ap = parser()
    ap.add_argument("--limit", type=float, default=248.0)
    ap.add_argument("--visible", type=float, default=1.0)
    ap.set_defaults(
        source=ROOT / "controls/poker_first.npz",
        cut=185,
        length=454,
        knots=[24, 50, 75, 111, 174],
        jobs=6,
        sigma=0.31,
        rounds=165,
        seed=761,
        pop=22,
    )
    search(ap.parse_args(), loss)
