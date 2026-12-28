"""PPO through acquisition, all five revolutions and an active brake.

The policy observes estimated physical descriptors. Joint angles are sampled
at 50 Hz during the first revolution and the same four frames precede each
steady turn or brake. Training restarts use poses reached by the actor.
"""

import argparse
import time

import numpy as np
import torch
from hand import ROOT, axis
from pen_balance import EXPOSURES, READS, SPAN
from pen_catch import metrics, ppo
from pen_characterize import prepare, randomize
from pen_condition import begin, entry, init, revise, turn
from pen_lab import U0, WORK, Batch, grasp
from pen_policy import JOINT_LAGS, LAGS, SAMPLE, motion, run_net
from pen_release import seed_actor
from pen_response import FRAMES, SAMPLES
from pen_rl import Learner, camera, cycle_score, phase
from pen_short import EDGE
from pen_turn import energy, finish
from spin import FWD, SPEED
from toss_robust import deliver

MODELS = ROOT / "models"
NAMES = ("grip", "enter", "move", "again", "follow", "turn", "brake")
LR = (0.00029, 0.00036, 0.00039, 0.00046, 0.00047, 0.00041, 0.00082)
NOISE = (0.034, 0.054, 0.041, 0.062, 0.049, 0.044, 0.095)


def brake_basis():
    t = np.arange(0, 720, 2)
    rows = []
    for center, dur in [(16, 28), (56, 48), (121, 78), (178, 86)]:
        env = 0.5 + 0.5 * np.cos(np.pi * np.clip((t - center) / dur, -1.0, 1.0))
        for k, b in (
            (13, 0.11),
            (14, 0.04),
            (15, 0.20),
            (18, 0.11),
            (19, 0.046),
            (20, 0.20),
        ):
            v = np.zeros((len(t), 22))
            v[:, k] = b * env
            rows.append(v)
    return np.stack(rows)


def initialize(opt):
    net = dict(np.load(EDGE))
    net.update(dict(np.load(MODELS / "pen_resume.npz")))
    net.update(dict(np.load(opt.descriptor)))
    net["brake_base"] = net["rest"]
    net["brake_basis"] = brake_basis()
    net["probe"] = U0
    actors = {}
    for k, lr in zip(NAMES, LR, strict=True):
        base = "turn" if k in ("brake", "follow") else k
        agent = Learner(net[base + "_w0"].shape[0] + 6, len(net[base + "_basis"]), lr)
        if k != "brake":
            seed_actor(net, agent, k)
        actors[k] = agent
    for k, a in actors.items():
        a.export(net, k)
    if opt.resume:
        net.update(dict(np.load(opt.resume)))
        for k, a in actors.items():
            seed_actor(net, a, k)
    return net, actors


def collect(net, agents):
    m = {
        k: v
        for k, v in net.items()
        if not k.startswith(("catch_", "first_", "held_", "infer_", "refine_"))
    }
    for k, a in agents.items():
        a.export(m, k)
    return m


def learn(items, agents):
    ret = np.zeros(len(items[0][-1]))
    batch = {k: [] for k in agents}
    for name, h, a, mu, eligible, reward in reversed(items):
        agent = agents[name]
        discount = 0.66 if name in ("grip", "move") else 0.79
        ret = reward + discount * ret
        if eligible.sum() >= 8:
            batch[name].append((h[eligible], a[eligible], mu[eligible], ret[eligible]))
        v = agent.critic(torch.FloatTensor(h)).detach().numpy().ravel()
        ret = np.where(eligible, 0.76 * ret + 0.24 * v, 0.0)
    for name, it in batch.items():
        if it:
            obs, actions, mus, returns = zip(*it, strict=True)
            a = agents[name]
            ppo(
                a.actor,
                a.critic,
                a.oa,
                a.oc,
                np.vstack(obs),
                torch.cat(actions),
                np.concatenate(returns),
                torch.cat(mus),
                a.std,
                epochs=5,
            )


def fresh(rng, n):
    z = randomize(rng, n)
    # Keep a small share of ordinary single-slug mirror pairs in the curriculum.
    exact = rng.random(n) < 0.18
    z[exact, :5] = [14, 14, 0.7, 2 / 7, 0.0]
    z[exact, 1] *= rng.choice([-1.0, 1.0], exact.sum())
    x = grasp(rng, n, rng.uniform(0.9, 1.35))
    return z, x


def run(lab, net, agents, trial, rng, noise, warm=False):
    again = len(trial) > 2
    z, x = trial[:2]
    n = len(x)
    ids = prepare(lab, z)
    lag = z[:, 5].astype(int)
    bias = rng.normal(0, 0.00025, (n, 1, 22))

    def see(q, drop=0.045):
        return camera(q, rng, sigma=0.153, drop=drop) + z[:, None, None, 9:11]

    def enc(q):
        return q[:, :, :22] + bias + rng.normal(0, 0.00045, (*q.shape[:2], 22))

    items = []
    energy_sum = np.zeros(n)

    def plan(name, h, base=None):
        agent = agents[name]
        a = agent.act(h, NOISE[NAMES.index(name)] * noise)
        items.append([name, h, agent.u, agent.mu, active.copy(), None])
        diff = ((a - run_net(net, name, h)) ** 2).sum(1)
        return motion(net, base or name, a), diff

    def penalty(s, r, deviation):
        w, j, h = energy(s, r)
        energy_sum[:] += w
        return 1.85 * w + 0.022 * j + 0.79 * h + 0.23 * deviation

    if again:
        d = trial[2]
        px = see(trial[3][:, None], 0.02)[:, 0]
        q = enc(x[:, None, 1:30])[:, 0]
        prior = trial[4]
        active = np.ones(n, bool)
    else:
        prior = np.tile(U0, (n, 4, 1))
        s, r = lab.rollout(ids, x, np.tile(U0, (SPAN // 2, 1)))
        pre = np.concatenate([x[:, None, 1:30], s[:, :, 1:30]], 1)
        pp = see(pre[:, np.maximum(EXPOSURES, 0)], 0.014)
        ee = enc(pre[:, READS])
        d = begin(net, pp, ee)
        px = pp[:, -1]
        q = ee[:, -1]
        x = s[:, -1].copy()
        active = (
            (r[:, 0, 0] > -1e-7)
            & (r[:, -1, 1] > 0.005)
            & (r[:, :, 0].min(1) > -0.0013)
            & ((abs(s[:, :, 30:52]) / SPEED).max((1, 2)) <= 1.0)
        )
    phi0 = phase(x[:, 1:30])
    initial, h = init(net, d, px, q, again)
    u0, dev = plan("move" if again else "grip", h)
    g, r = lab.rollout(ids, x, deliver(u0, prior, lag))
    score, v = metrics(g, r, z)
    a = axis(g[:, :, 26:30])
    low = np.hypot(a @ FWD, a[:, :, 1]).min(1)
    support = (r[:, :, 1] > 0.005).mean(1)
    good = (v[:, -3] <= 1.0) & (v[:, -2] < 1.3) & (low > 0.08)
    if again:
        good &= support > 0.90
    items[-1][-1] = (
        0.48 * score
        + 1.33 * good
        + 0.92 * np.clip((low - 0.093) / 0.058, -1, 1)
        - penalty(g, r, dev)
        + 0.46 * support
    )
    active = active & good
    results = [active.mean()]
    p0 = see(g[:, FRAMES[(FRAMES > 0) & (FRAMES < 240)] - 1, 1:30])
    e0 = enc(g[:, SAMPLES[(SAMPLES > 0) & (SAMPLES <= 240)] - 1, 1:23])
    h = entry(
        net, d, initial, p0[:, np.searchsorted(FRAMES, SAMPLE) - 1], e0[:, -1], again
    )
    u1, dev = plan("again" if again else "enter", h)
    s, r = lab.rollout(ids, g[:, -1].copy(), deliver(u1, u0, lag))
    prev = u1
    acc = np.unwrap(np.column_stack([phi0, phase(g[:, :, 1:30])]), axis=1)
    total = (acc[:, -1] - acc[:, 0]) / (2 * np.pi)
    origin = phase(g[:, -1, 1:30])
    if not again:
        p1 = see(s[:, FRAMES[FRAMES > 240] - 241, 1:30], 0.108)
        e1 = enc(s[:, SAMPLES[SAMPLES > 240] - 241, 1:23])
        p = np.concatenate([px[:, None], p0, p1], 1)
        e = np.concatenate([q[:, None], e0, e1], 1)
        d = revise(net, p, e, np.concatenate([u0, u1], 1), d)
    for k in range(1, 6):
        val, ok, parts = cycle_score(s, r, z, origin)
        angle = np.unwrap(np.column_stack([origin, phase(s[:, :, 1:30])]), axis=1)
        total += (angle[:, -1] - angle[:, 0]) / (2 * np.pi)
        delta = abs(total - k)
        ok &= delta < 0.125
        items[-1][-1] = (
            val
            + 1.03 * ok
            + 0.33 * np.clip((parts[:, 1] - 0.102) / 0.06, -1, 1)
            - 0.41 * np.minimum(2.0, delta * 10)
            - penalty(s, r, dev)
        )
        active = active & ok
        results.append(active.mean())
        if warm and k == 1:
            if noise:
                learn(items, agents)
            return None, np.r_[results, items[0][-1].mean(), items[1][-1].mean()]
        if not again and k == 1:
            pix = p1[:, -4:]
            joint = e1[:, [-4, -1]]
        else:
            pix = see(s[:, -LAGS - 1, 1:30], 0.10)
            joint = enc(s[:, -JOINT_LAGS - 1, 1:23])
        h = turn(net, d, pix, joint, k)
        name = "brake" if k == 5 else ("follow" if k == 1 and not again else "turn")
        u, dev = plan(name, h, "brake" if k == 5 else "turn")
        origin = phase(s[:, -1, 1:30])
        s, r = lab.rollout(ids, s[:, -1].copy(), deliver(u, prev, lag))
        prev = u
    stop = finish(s, r, z, phi0)
    end = np.unwrap(np.column_stack([origin, phase(s[:, :, 1:30])]), axis=1)
    err = abs(total + (end[:, -1] - end[:, 0]) / (2 * np.pi) - 5)
    stop &= err < 0.06
    a = axis(s[:, :, 26:30])
    radius = np.hypot(a @ FWD, a[:, :, 1]).min(1)
    wobble = np.ptp(end[:, -501:], 1)
    on = (r[:, -500:, 1] > 0.005).mean(1)
    value = (
        2.43 * stop
        - 0.45 * np.clip(err * 20, 0.0, 2)
        + 0.51 * np.clip((radius - 0.09) / 0.068, -1, 1)
        - 0.24 * np.minimum(3.0, wobble * 9)
        + 0.36 * on
        - penalty(s, r, dev)
    )
    items[-1][-1] = value
    if noise:
        learn(items, agents)
    retain = (on > 0.89) & (s[:, -1, 25] > 0.08) & (r[:, -1, 1] > 0.005)
    passed = active & stop
    data = (z, s[:, -1].copy(), d, s[:, -21, 1:30].copy(), prev[:, -4:].copy())
    results.extend(
        [
            passed.mean(),
            retain.mean(),
            energy_sum.mean(),
            np.mean(passed[z[:, 4] > 0]) if np.any(z[:, 4] > 0) else 0.0,
            np.mean(passed[z[:, 3] < 0.326]) if np.any(z[:, 3] < 0.326) else 0.0,
        ]
    )
    return (data, retain, passed), np.asarray(results)


def select(data, mask):
    return tuple(v[mask] for v in data)


def validate(lab, net, agents, n, warm):
    rng = np.random.default_rng(639651)
    case = fresh(rng, n)
    state, m = run(lab, net, agents, case, rng, 0.0, warm)
    if warm:
        return m, m[1] + 0.32 * m[0] + 0.047 * m[-1] + 0.024 * m[-2]
    data, hold, first = state
    data = select(data, hold)
    (_, _hh, second), v = run(lab, net, agents, data, rng, 0.0)
    both = np.sum(first[hold] & second) / n
    any_pass = (first.sum() + np.sum(~first[hold] & second)) / n
    merit = (
        0.76 * m[6]
        + 0.26 * m[7]
        + 0.21 * m[9]
        + 0.22 * m[10]
        + 0.59 * v[6]
        + 0.17 * v[7]
        + 0.4 * both
        + 0.32 * any_pass
        - 0.08 * (m[8] + v[8])
    )
    return np.r_[m, v[6:9], both, any_pass], merit


def train(opt):
    rng = np.random.default_rng(opt.seed)
    torch.manual_seed(opt.seed)
    net, actors = initialize(opt)
    lab = Batch(opt.jobs)
    start = time.monotonic()
    records = []
    saved = collect(net, actors)
    best = -np.inf
    last = None
    try:
        for i in range(opt.iters + 1):
            warm = i < opt.warm
            if i == opt.warm and i:
                for k in ("grip", "enter"):
                    seed_actor(saved, actors[k], k)
                    actors[k].oa = torch.optim.Adam(
                        actors[k].actor.parameters(), lr=LR[NAMES.index(k)] * 0.76
                    )
                best = -np.inf
            if i % opt.every == 0 or i == opt.iters:
                values, merit = validate(lab, net, actors, opt.dev, warm)
                print(
                    i,
                    round(time.monotonic() - start),
                    "dev",
                    values.round(3),
                    flush=True,
                )
                records.append(np.r_[i, merit, values, np.zeros(16 - len(values))])
                if merit > best:
                    best = merit
                    saved = collect(net, actors)
                    saved["ppo_epoch"] = i
                    np.savez_compressed(WORK / (opt.out + ".npz"), **saved)
                np.savetxt(WORK / (opt.out + ".txt"), records)
                if i == opt.snapshot:
                    np.savez_compressed(WORK / (f"{opt.out}_{i}.npz"), **saved)
            if i == opt.iters:
                break
            r = i / opt.warm if warm else (i - opt.warm) / (opt.iters - opt.warm)
            noise = 1.0 - 0.62 * r
            if not warm and last and i % 3 == 2:
                old, mask, _ = last
                case = select(old, mask)
            else:
                case = fresh(rng, opt.n)
            last, _ = run(lab, net, actors, case, rng, noise, warm)
    finally:
        lab.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=7)
    p.add_argument("--seed", type=int, default=364475)
    p.add_argument("--n", type=int, default=148)
    p.add_argument("--dev", type=int, default=240)
    p.add_argument("--warm", type=int, default=195)
    p.add_argument("--iters", type=int, default=765)
    p.add_argument("--every", type=int, default=15)
    p.add_argument("--snapshot", type=int, default=435)
    p.add_argument("--out", default="complete")
    p.add_argument("--descriptor", default=MODELS / "pen_descriptor.npz")
    p.add_argument("--resume")
    train(p.parse_args())
