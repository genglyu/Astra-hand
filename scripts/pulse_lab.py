"""Batched offline wrist rollouts at the same feedback timestamps as the T800.

Release states come from free, continuous dual-hand trials. Training uses a
local wrist frame, randomized delays, friction, gravity and image omissions.
"""

import numpy as np
from hand import axis
from pass_cycle import blend, state
from pass_fast import FLEX, HOP, UNTIL, apply, features
from pass_lab import Wrist, held_out
from pen_condition import begin, entry, init, revise, turn
from pen_policy import GATES, JOINT_LAGS, LAGS, SAMPLE, motion, run_net
from pen_response import CENTER, FRAMES, SAMPLES
from pen_rl import camera, phase
from pen_turn import energy, finish
from pulse_policy import STEP, adjust, observe, regulate
from spin import FWD, SPEED


class Fixture(Wrist):
    def begin(self, samples):
        super().begin(samples)
        if "fifo" in samples:
            self.fifo[:] = samples["fifo"]
        for i, m in enumerate(self.models[: len(self.x)]):
            m.opt.gravity[:] = samples["gravity"][i]
            act = self.base.actuator_gainprm[:, 0] * samples["mult"][i]
            m.actuator_gainprm[:, 0] = act
            m.actuator_biasprm[:, 1] = -act
            m.geom("barrel").solref[0] = samples["soft"][i]
        self.ms = self.models[: len(self.x)]


def domain(data, rng, protocol="bank"):
    n = len(data["z"])
    noisy = data["hardware"]
    if protocol == "random":
        delayed = rng.random(n) < 0.48
        mult = rng.uniform(0.927, 1.073, (n, 22))
        soft = rng.uniform(0.00295, 0.00408, n)
    else:
        delayed = (
            noisy if protocol == "bank" else np.full(n, protocol in ("stress", "lag"))
        )
        scale = (
            noisy if protocol == "bank" else np.full(n, protocol in ("stress", "gain"))
        )
        mult = 1.0 + scale[:, None] * rng.uniform(-0.07, 0.07, (n, 22))
        soft = 0.003 + 0.001 * (
            noisy if protocol == "bank" else np.full(n, protocol in ("stress", "soft"))
        )
    gravity = np.tile([0.0, 0.0, -9.81], (n, 1))
    if protocol == "random":
        gravity[:, :2] = rng.uniform(-0.06, 0.06, (n, 2))
    return dict(
        data,
        hardware=delayed,
        mult=mult,
        soft=soft,
        gravity=gravity,
        bias=rng.normal(0.0, 0.00022, (n, 22)),
    )


def angles(x, rng, bias):
    return x[:, :22] + bias + rng.normal(0.0, 0.00036, bias.shape)


def photo(x, rng):
    p = camera(x, rng, sigma=0.18, drop=0.0)
    a = axis(x[:, 25:29])
    misses = 0.12 + 0.27 * (a[:, 2] < -0.11) + 0.29 * (abs(a[:, 1]) > 0.60)
    p[rng.random(len(x)) < misses] = np.nan
    return p


def start(data, net):
    p, e = data["frames"], data["enc"]
    n = len(e)
    return dict(
        data,
        d=begin(net, p, e),
        origin=phase(data["x"][:, 1:30]),
        total=np.zeros(n),
        previous=np.stack([e[:, 7:9].mean(1), e[:, -1]], axis=1),
        images=p[:, -2:],
        old=np.zeros((n, 6)),
        relief=np.zeros(n),
        live=np.ones(n, bool),
        repeat=np.zeros(n, bool),
    )


def changed(a, lab, **kwargs):
    return dict(
        a, x=lab.x.copy(), command=lab.last.copy(), fifo=lab.fifo.copy(), **kwargs
    )


def observation(net, d, part, init_state, again, photos, joints, k):
    if k == 0:
        first, h = init(net, d, photos[0], joints[0], again)
        part = head = "move" if again else "grip"
    elif k == 1:
        h = entry(
            net,
            d,
            init_state,
            np.stack([photos[j] for j in SAMPLE], 1),
            joints[240],
            again,
        )
        first, part, head = (
            init_state,
            ("again" if again else "enter"),
            ("again" if again else "enter"),
        )
    else:
        j = k - 1
        px = np.stack([photos[GATES[k] - i] for i in LAGS], 1)
        enc = np.stack([joints[GATES[k] - i] for i in JOINT_LAGS], 1)
        h = turn(net, d, px, enc, j)
        part = "brake" if j == 5 else "turn"
        first = init_state
        head = "follow" if j == 1 and not again else part
    return first, motion(net, part, run_net(net, head, h))


def evaluate(arr, s, r, t):
    n = len(s)
    a = axis(s[:, :, 26:30])
    radius = np.hypot(a[:, :, 1], a @ FWD)
    phi = phase(arr["x"][:, 1:30])
    w = np.unwrap(np.column_stack([phi, phase(s[:, :, 1:30])]), axis=1)
    delta = (w[:, -1] - w[:, 0]) / (2 * np.pi)
    total = arr["total"] + delta
    avg = radius.mean(1)
    low = radius.min(1)
    depth = -r[:, :, 0].min(1) * 1000
    peak = (abs(s[:, :, 30:52]).max(1) / SPEED).max(1)
    support = (r[:, :, 1] > 0.005).mean(1)
    safe = (peak <= 1.0) & (depth < 1.30)
    move = low > 0.08
    if t == 0:
        goal = 0
    elif t < 2640:
        goal = 1 + (t - 240) // 480
        move &= (
            (abs(delta - 1.0) < 0.125)
            & (abs(total - goal) < 0.125)
            & (avg > 0.29)
            & (support > 0.9)
        )
    else:
        goal = 5
        move &= finish(s, r, arr["z"], arr["origin"]) & (abs(total - 5.0) < 0.06)
    keep = move & safe
    work, travel, heat = energy(s, r)
    result = {
        "depth": depth,
        "peak": peak,
        "delta": delta,
        "average": avg,
        "low": low,
        "total": total,
        "support": support,
        "move": move,
        "safe": safe,
        "live": arr["live"] & keep,
        "valid": keep,
        "work": work,
        "travel": travel,
        "heat": heat,
        "goal": np.full(n, goal),
    }
    return result


def batch(
    lab,
    net,
    arr,
    rng,
    cycles=7,
    *,
    again=False,
    disable=False,
    observe_block=None,
    trace=False,
):
    lab.begin(arr)
    n = len(arr["x"])
    d = arr["d"]
    q = arr["previous"][:, -1]
    joints = {-20: arr["previous"][:, 0], 0: q}
    photos = {
        -60: arr["images"][:, 0],
        -20: arr["images"][:, 1],
        0: arr["images"][:, 1],
    }
    zero = np.zeros((n, len(FLEX)))
    last = zero
    first = None
    commands = []
    stamps = []
    all_events = []
    pulse = not disable and ("pulse_limit" in net or "pulse_layers" in net)
    for k, t0 in enumerate(GATES[:cycles]):
        if k == 2 and not again:
            imgs = np.stack([photos[i] for i in FRAMES], 1)
            e = np.stack([joints[i] for i in SAMPLES], 1)
            d = revise(net, imgs, e, np.concatenate(commands, axis=1), d)
            arr = dict(arr, d=d)
        first, target = observation(net, d, None, first, again, photos, joints, k)
        commands.append(target)
        if observe_block is not None:
            observe_block(arr, k, target)
        clips = []
        residual = arr["old"]
        relief = arr["relief"]
        for t in range(t0, t0 + len(target[0]) * 2, STEP):
            j = (t - t0) // 2
            start = t - t0
            if t % HOP == 0 and t < 2640:
                window = target[:, j : j + HOP // 2]
                view = np.stack([photos[t - 60], photos[t - 20]], axis=1)
                pair = np.stack([joints[t - 20], joints[t]], axis=1)
                if t <= UNTIL and not again and "fast_layers" in net:
                    h = features(net, t, d, view, pair, last)
                    nxt = np.tanh(run_net(net, "fast", h)) if t < UNTIL else zero
                    window[:] = apply(net, window, last, nxt)
                    last = nxt
                elif t >= 720 and "loop_layers" in net:
                    h = state(net, start, d, view, pair, last)
                    nxt = np.tanh(run_net(net, "loop", h)) if start < 440 else zero
                    window[:] = blend(net, window, last, nxt)
                    last = nxt
            cmd = target[:, j : j + STEP // 2]
            if pulse and 240 <= t < 2640:
                prev, now = joints[t - 20], joints[t]
                if "pulse_limit" in net:
                    cmd[:], relief = regulate(net, relief, prev, now, cmd)
                if "pulse_layers" in net:
                    x = observe(t - 240, d, prev, now, cmd, residual)
                    nxt = np.tanh(run_net(net, "pulse", x)) if t - t0 < 460 else zero
                    cmd[:] = adjust(net, cmd, residual, nxt)
                    residual = nxt
            s, r = lab.segment(cmd)
            clips.append((s, r))
            if t % 40 == 0:
                photos[t + 20] = photo(s[:, -1, 1:30], rng)
            joints[t + 20] = angles(s[:, -1, 1:23], rng, arr["bias"])
        s, r = [np.concatenate([z[i] for z in clips], axis=1) for i in (0, 1)]
        record = evaluate(arr, s, r, t0)
        if trace:
            all_events.append((s, r))
        stamps.append(record)
        t = t0 + 2 * target.shape[1]
        arr = changed(
            arr,
            lab,
            total=record["total"],
            live=record["live"],
            previous=np.stack([joints[t - 20], joints[t]], axis=1),
            images=np.stack([photos[t - 60], photos[t - 20]], axis=1),
            pixel_tail=np.stack([photos[t - i] for i in LAGS], axis=1),
            angle_tail=np.stack([joints[t - i] for i in JOINT_LAGS], axis=1),
            old=residual,
            relief=relief,
            fast=last,
        )
    if trace:
        all_events.append((commands, photos, joints))
    return (
        arr,
        {key: np.stack([r[key] for r in stamps], 1) for key in stamps[0]},
        all_events,
    )


def retry(arr, *, forget=False):
    n = len(arr["x"])
    return dict(
        arr,
        origin=phase(arr["x"][:, 1:30]),
        total=np.zeros(n),
        d=np.tile(CENTER, (n, 1)) if forget else arr["d"],
        old=np.zeros((n, 6)),
        relief=np.zeros(n),
        repeat=np.ones(n, bool),
        live=np.ones(n, bool),
    )


def summary(result):
    return np.round(
        [
            *result["live"].mean(0),
            result["safe"].all(1).mean(),
            result["move"].all(1).mean(),
            np.median(result["depth"].max(1)),
            np.quantile(result["depth"].max(1), 0.9),
            result["work"].sum(1).mean(),
            result["heat"].sum(1).mean(),
        ],
        3,
    )


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    from time import monotonic

    from hand import ROOT
    from pen_lab import WORK

    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=12)
    p.add_argument("--data", type=Path, default=WORK / "passed.npz")
    p.add_argument("--model", type=Path, default=ROOT / "models/desk_spin.npz")
    p.add_argument(
        "--domain", nargs="+", default=["plain", "stress", "soft", "lag", "bank"]
    )
    p.add_argument("--n", type=int, default=160)
    p.add_argument("--limit", type=float, nargs="+", default=[0.0, 0.235])
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--validation", action="store_true")
    p.add_argument("--seed", type=int, default=910250)
    p.add_argument("--save", type=Path)
    args = p.parse_args()
    data = dict(np.load(args.data))
    mask = held_out(data) if args.validation else ~held_out(data)
    data = {k: v[mask][: args.n] for k, v in data.items()}
    tic = monotonic()
    lab = Fixture(args.jobs)
    model = dict(np.load(args.model))
    output = {}
    try:
        for name in args.domain:
            for setting in args.limit:
                net = model.copy()
                if setting > 0:
                    net["pulse_limit"] = setting
                rng = np.random.default_rng(args.seed)
                arr = start(domain(data, rng, name), net)
                for i in range(args.repeat):
                    if i:
                        arr = retry(arr)
                    arr, result, extra = batch(lab, net, arr, rng, again=i > 0)
                    key = f"{name}_{setting}_{i}"
                    print(key, round(monotonic() - tic, 1), summary(result), flush=True)
                    output.update({key + "_" + k: v for k, v in result.items()})
    finally:
        lab.close()
    if args.save:
        np.savez_compressed(args.save, **output)
