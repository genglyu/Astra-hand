"""What can be inferred in time to catch a pen with the more conservative throw?"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from hand import ROOT
from pen_crosscheck import load, read
from pen_lab import WORK
from pen_protocol import checksum, dump
from toss_anchor import compensate, shift
from toss_chain import generate
from toss_field import FOLDER, WEIGHT
from toss_hold import update
from toss_id import predict
from toss_identify import fit
from toss_lab import PalmBatch, project
from toss_policy import policy
from toss_response import SCHEMES, estimate, features
from toss_robust import deliver, prepare

MODEL = ROOT / "models/pen_toss_read.npz"


def collect(lab, net, rng, n):
    start, z, ref = generate(lab, rng, n)
    k = prepare(lab, z)
    lag = z[:, 8].astype(int)
    bias = rng.normal(0, 0.00025, (n, 22))
    outage = rng.random(n) < 0.125

    def enc(q):
        return q + bias + rng.normal(0, 0.00045, q.shape)

    def view(q):
        p = project(q) + z[:, None, None, 9:11]
        p += rng.normal(0, 0.16, p.shape)
        p[rng.random(p.shape[:2]) < 0.029] = np.nan
        return p

    q0 = enc(start[:, 1, 1:23])
    ref[rng.random(n) < 0.013] = np.nan
    corr = shift(net, ref, ref, q0)
    lift = compensate(net, policy(net, ref[:, None], q0, "lift"), corr, "lift")
    b, _ = lab.rollout(k, start[:, 1], deliver(lift, None, lag))
    p = view(b[:, [19, 59], 1:30])
    p[outage, 1] = np.nan
    p = np.concatenate([ref[:, None], p], 1)
    q1 = enc(b[:, -1, 1:23])
    u = compensate(net, policy(net, p, q1, "receive"), corr, "receive")
    c, _ = lab.rollout(k, b[:, -1].copy(), deliver(u[:, :40], lift, lag))
    v = view(c[:, [19, 59], 1:30])
    v[outage] = np.nan
    q2 = enc(c[:, -1, 1:23])
    tail = update(net, u[:, 40:], "touch", ref, ref, v, q2)
    d, _ = lab.rollout(k, c[:, -1].copy(), deliver(tail[:, :80], u[:, :40], lag))
    w = view(d[:, [-61, -21], 1:30])
    q3 = enc(d[:, -1, 1:23])
    return np.concatenate([p, v, w], axis=1), np.stack([q0, q1, q2, q3], 1), z[:, 1]


def train(opt):
    rng = np.random.default_rng(opt.seed)
    torch.manual_seed(opt.seed)
    file = WORK / (opt.out.stem + "_obs.npz")
    if opt.reuse:
        with np.load(file) as src:
            p, e, y = (src[k] for k in ("p", "e", "y"))
    else:
        t0 = time.monotonic()
        lab = PalmBatch(opt.jobs)
        net = load(opt.model)
        bank = []
        try:
            for j in range(opt.batches):
                bank.append(collect(lab, net, rng, opt.size))
                if j % 12 == 0:
                    print(j, round(time.monotonic() - t0), flush=True)
        finally:
            lab.close()
        p, e, y = (np.concatenate(v) for v in zip(*bank, strict=True))
        np.savez(file, p=p, e=e, y=y)
    result = {"policy_sha256": checksum(opt.model)}
    for name in SCHEMES:
        fit(result, name, features(name, p, e), y, opt.epochs)
    np.savez_compressed(opt.out, **result)


def evaluate(opt):
    root = opt.test
    net = load(opt.out)
    cfg = read(root / "protocol.json")
    assert cfg["model"] == str(net["policy_sha256"])
    out = {
        "model": checksum(opt.out),
        "purpose": "Offline readout. The catch policy cannot see predictions. Labels only used here. Samples from the first throw only. Every case retained.",
        "input_length": SCHEMES,
    }
    for mode in cfg["modes"]:
        if mode == "base":
            continue
        r = read(root / mode / "rows.json")["records"]
        f = load(root / mode / "records.npz")
        p = f["pixels"][:, 0]
        q = f["encoders"][:, 0]
        y = np.array([v["z"][1] for v in r])
        home = np.array([v["throws"][0]["home"] for v in r])
        all_home = np.array([all(t["home"] for t in v["throws"]) for v in r])
        predict_all = {}
        for name, (ni, nj) in SCHEMES.items():
            v = predict(net, name, features(name, p, q))
            for j in range(len(y)):
                # Check with cropped, timestamp-available input only.
                a = estimate(net, name, p[j, :ni], q[j, :nj])
                assert abs(a - v[j]) < 1e-7
            predict_all[name] = v
        for g in ["all", *cfg["groups"]]:
            ind = np.array([g == "all" or v["group"] == g for v in r])
            h = out[mode + "/" + g] = {
                "count": int(ind.sum()),
                "home": int(home[ind].sum()),
                "all_home": int(all_home[ind].sum()),
            }
            for name, v in predict_all.items():
                ok = (y * v > 0) & ind
                err = np.abs(v[ind] - y[ind])
                h[name] = {
                    "correct": int(ok.sum()),
                    "mae_mm": float(err.mean()),
                    "p90_mm": float(np.percentile(err, 90)),
                    "joint_home": int((home & ok).sum()),
                    "joint_five": int((all_home & ok).sum()),
                }
        np.savez_compressed(root / mode / "balance_readout.npz", **predict_all)
        print(mode, out[mode + "/all"], flush=True)
    dump(root / "readout.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=WEIGHT)
    p.add_argument("--out", type=Path, default=MODEL)
    p.add_argument("--test", type=Path, default=FOLDER)
    p.add_argument("--jobs", type=int, default=5)
    p.add_argument("--seed", type=int, default=36726854)
    p.add_argument("--size", type=int, default=144)
    p.add_argument("--batches", type=int, default=216)
    p.add_argument("--epochs", type=int, default=64)
    p.add_argument("--reuse", action="store_true")
    p.add_argument("--evaluate", action="store_true")
    opt = p.parse_args()
    if not opt.evaluate:
        train(opt)
    else:
        evaluate(opt)
