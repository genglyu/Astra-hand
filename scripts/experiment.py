"""Evaluate closed-loop decisions on untouched paired Charge episodes."""

import argparse
import hashlib
import json
import multiprocessing as mp
import time
from pathlib import Path

import mujoco as mj
import numpy as np
from demo import OUT, model, save, simulate
from edge import BUNDLE, MODES, NOISE_Q, Controller, draw, load

POLICIES = ("fixed", "tuned", *MODES)
DOMAINS = {"reference": 0, "varied": 10, "stress": 20, "noisy": 10}


def setup(bundle):
    global net, hand, unit_inertia
    net = load(bundle)
    hand = model(True)
    unit_inertia = hand.body("pen").inertia.copy() / 0.014


def run_episode(mass_g, friction, delta, seed, mode, noise_q=NOISE_Q, *, weights=None):
    p = hand.body("pen")
    p.mass[0] = mass_g * 0.001
    p.inertia[:] = unit_inertia * p.mass[0]
    hand.geom("barrel").friction[0] = friction
    mj.mj_setConst(hand, mj.MjData(hand))
    result, data = simulate(
        "charge",
        hand,
        controller=Controller(net if weights is None else weights, mode, seed, noise_q),
        delta=delta,
    )
    result.update(delta=delta.tolist(), seed=seed, offset_mm=float(delta[1] * 1000))
    return result, data


def run_pair(job):
    return [run_episode(*job[:-1], mode, job[-1])[0] for mode in POLICIES]


def cases(seed, n, domain):
    params = np.random.default_rng(seed + 2)
    delta = draw(n, seed)
    for i in range(n):
        if domain == "reference":
            mass, mu = 14.0, 0.7
        elif domain in ("varied", "noisy"):
            mass, mu = params.uniform(13, 15), params.uniform(0.65, 0.75)
        elif domain == "stress":
            mass, mu = params.choice([12.0, 16.0]), params.choice([0.6, 0.8])
        yield (
            mass,
            mu,
            delta[i],
            seed * 1000 + i,
            NOISE_Q * (4 if domain == "noisy" else 1),
        )


def batch(opt):
    tic = time.monotonic()
    digest = hashlib.sha256(opt.model.read_bytes()).hexdigest()
    with mp.get_context("spawn").Pool(
        opt.jobs, initializer=setup, initargs=(opt.model,)
    ) as pool:
        for domain in opt.domain:
            rows = []
            domain_seed = opt.seed + DOMAINS[domain]
            for pair in pool.imap(run_pair, cases(domain_seed, opt.n, domain)):
                rows.append(pair)
                if len(rows) % 32 == 0 or len(rows) == opt.n:
                    passes = np.sum([[r["passed"] for r in p] for p in rows], axis=0)
                    print(
                        round(time.monotonic() - tic, 1),
                        domain,
                        len(rows),
                        dict(zip(POLICIES, passes.tolist())),
                        flush=True,
                    )
            opt.out.mkdir(exist_ok=True, parents=True)
            report = {
                "domain": domain,
                "seed": domain_seed,
                "n": len(rows),
                "model_sha256": digest,
                "trials": rows,
            }
            (opt.out / f"{domain}.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("trial", "compare"), nargs="?", default="trial")
    p.add_argument("--mode", choices=POLICIES, default="joint")
    p.add_argument("--model", type=Path, default=BUNDLE)
    p.add_argument("--offset-mm", type=float, default=0)
    p.add_argument("--seed", type=int, default=71243)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--n", type=int, default=512)
    p.add_argument(
        "--domain",
        nargs="+",
        choices=tuple(DOMAINS),
        default=list(DOMAINS),
    )
    p.add_argument("--out", type=Path, default=OUT / "edge")
    opt = p.parse_args()
    if not opt.model.is_file():
        p.error("Missing policy archive. Run ./run.sh train first.")
    with np.load(opt.model, allow_pickle=False) as archive:
        needed = MODES if opt.command == "compare" else [opt.mode]
        if any(mode in MODES and f"{mode}0_w0" not in archive for mode in needed):
            p.error(
                "The requested policy is missing. Use models/charge.npz for the full comparison or --mode joint for the mixed model."
            )
    if opt.jobs < 1 or opt.n < 1:
        p.error("Both --jobs and --n must be positive.")
    if opt.command == "compare":
        batch(opt)
    else:
        setup(opt.model)
        r, d = run_episode(
            14,
            0.7,
            np.array([0.0, opt.offset_mm * 0.001, 0.0, 0.0, 0.0]),
            opt.seed,
            opt.mode,
        )
        print(json.dumps(r, indent=2))
        save("charge", r, d, OUT / "trial")
        raise SystemExit(0 if r["passed"] else 1)
