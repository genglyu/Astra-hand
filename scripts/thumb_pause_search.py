"""Regenerate the nominal motion search. Search scores are not task acceptance."""

import sys
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from functools import lru_cache
from pathlib import Path

import cma
import hand
import mujoco as mj
import numpy as np
import spin
from mujoco import rollout
from thumb_pause import BASE, GRIP, STRIKE, prepare
from thumb_spin import initial
from thumb_trials import template


@lru_cache
def plant(sub):
    m = copy(template())
    m.opt.timestep = 0.001 / sub
    assert m.geom("barrel").id == 56
    return m, mj.MjData(m)


def simulate(z, sub=1, start=None):
    m, d = plant(sub)
    if start is None:
        start = np.r_[0, initial(), np.zeros(28)]
    s, _ = rollout.rollout(m, d, start, control=np.repeat(z, sub, 0))
    return s[0, sub - 1 :: sub, 1:30], s[0, sub - 1 :: sub, 30:]


@lru_cache
def nominal():
    return simulate(BASE[:440])


def grip_loss(job):
    x, h = job
    nom, nv = nominal()
    s, v = simulate(np.r_[prepare(h, x), BASE[110:190]])
    m, d = plant(1)
    cost = 0
    for ii in [169, 120 + h]:
        d.qpos[:] = s[ii]
        mj.mj_forward(m, d)
        for l, r in [(27, 33), (34, 40)]:
            g = min(mj.mj_geomDistance(m, d, i, 56, 0.003, None) for i in range(l, r))
            cost += max(0, g * 1e3 + 0.035) * 12
        cost += np.linalg.norm(s[ii, 22:25] - [0.070, 0.0159, 0.1352]) * 600
        cost += np.linalg.norm(hand.axis(s[ii, 25:])[1:]) * 90

    def comp(i):
        a = s[i - 190]
        b = nom[i]
        va = v[i - 190]
        vb = nv[i]
        return (
            np.linalg.norm((a[22:25] - b[22:25]) * 1e3)
            + np.linalg.norm(hand.axis(a[25:]) - hand.axis(b[25:])) * 70
            + np.linalg.norm((va[22:25] - vb[22:25]) * 40)
        )

    axes = [5, 6, 9, 10]
    cost += (
        comp(109) * 2
        + 0.4 * comp(179)
        + 0.25 * comp(189)
        + np.linalg.norm((s[-81, axes] - nom[109, axes]) * 1e2)
    )
    return cost


@lru_cache
def restored(sub, h):
    z = prepare(h)
    s, v = simulate(z, sub)
    return np.r_[len(z) * 0.001, s[-1], v[-1]]


def strike_loss(job):
    x, sub, h = job
    nom, nv = nominal()
    # This intermediate search is unconstrained. The scan below replaces the
    # first 18 middle finger side targets before any paired trials.
    z = BASE[110:440].copy()
    z[:33, [5, 6, 9, 10]] += x[:4] * 0.001
    z[10:50, [0, 1, 2, 4]] += x[4:] * 0.001
    s, v = simulate(z, sub, restored(sub, h))
    diff = s - nom[110:440]
    vel = v - nv[110:440]
    ax = hand.axis(s[:, 25:]) - hand.axis(nom[110:440, 25:])
    i = [90, 145, 200, 255, 300, 329]
    delta = (
        np.linalg.norm(diff[i, 22:25], axis=1) * 1e3
        + np.linalg.norm(ax[i], axis=1) * 15
        + np.linalg.norm(vel[i, 22:25], axis=1) * 18
    )
    return np.log(1 + delta).mean() + max(
        0, (abs(v[:, :22] / spin.SPEED).max() - 0.994) * 100
    )


def search(pool, loss, mu, sigma, seed, pop, iters, scenes):
    es = cma.CMAEvolutionStrategy(
        mu, sigma, {"popsize": pop, "seed": seed, "verbose": -9}
    )
    for _ in range(iters):
        xs = es.ask()
        ys = (
            np.array(list(pool.map(loss, [(x, *s) for x in xs for s in scenes])))
            .reshape(pop, -1)
            .mean(1)
        )
        es.tell(xs, ys.tolist())
    return es.best.x


def scan(job):
    from thumb_pause import plan
    from thumb_trials import degrees_xy

    sub, h, val = job
    z = plan(True, h - 30)[-1040:]
    z[17, 10] = val
    s, _ = simulate(z, sub, restored(sub, h))
    ang = degrees_xy(hand.axis(s[:, 25:]))
    return int(
        abs(ang[-1] - 360) < 18
        and np.linalg.norm(np.ptp(s[-500:, 22:25], axis=0)) < 0.004
        and ang[290] - ang[70] > 210
        and np.linalg.norm(s[-1, 22:25] - [0.07, 0.016, 0.135]) < 0.06
    )


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(15) as pool:
        x = search(
            pool, grip_loss, [0] * 12, 0.65, 42, 32, 55, [(100,), (300,), (490,)]
        )
        np.save(folder / "grip.npy", x)
        np.testing.assert_allclose(x, GRIP)
        y = search(
            pool,
            strike_loss,
            [-0.5, 7, -5, 17, 0, 0, 0, 0],
            3,
            412,
            24,
            65,
            [(b, h) for b in (1, 2) for h in (85, 160, 280, 395, 510)],
        )
        np.save(folder / "strike.npy", y)
        np.testing.assert_allclose(y, STRIKE)
        vals = np.linspace(0.02, 0.30, 57)
        scores = list(
            pool.map(
                scan,
                [
                    (b, h, val)
                    for val in vals
                    for b in (1, 2)
                    for h in (70, 110, 150, 210, 330, 510)
                ],
            )
        )
        print(vals[np.argmax(np.array(scores).reshape(-1, 12).sum(1))])
