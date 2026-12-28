"""Learn a transport risk prior on the training bank, evaluate on unused starts.

Long carries and short pickups have different failure modes. Only the selected
grip geometry, never the actual mass/balance/friction, is used to rank a carry.
"""

import argparse
from pathlib import Path

import numpy as np
from hand import ROOT
from hold_train import experiment
from pen_lab import WORK
from pen_policy import run_net
from pen_protocol import checksum, dump
from pick_lab import Jig
from pick_world import OUT


class Session:
    def __init__(self, net):
        self.net = net

    def act(self, obs, std):
        return run_net(self.net, "carry", obs)


def summary(a, yaw):
    def part(v):
        return {
            "n": len(v),
            "kept": int(v[:, 0].sum()),
            "rate": float(v[:, 0].mean()),
            "median_drift_mm": float(np.median(v[:, 2])),
            "p90_peak_mm": float(np.quantile(v[:, 3], 0.9)),
            "median_last_force": float(np.median(v[:, 4])),
        }

    return {
        "all": part(a),
        **{str(int(g)): part(a[yaw == g]) for g in sorted(set(yaw))},
    }


def main(args):
    data = dict(np.load(args.data))
    net = dict(np.load(args.net))
    lab = Jig(args.jobs)

    def score(indices, active):
        batches = []
        for i in range(0, len(indices), 112):
            items = indices[i : i + 112]
            bank = {k: v[items] for k, v in data.items()}
            batches.append(
                experiment(
                    lab,
                    net,
                    Session(net),
                    bank,
                    np.random.default_rng(args.seed + i),
                    length=args.steps,
                    baseline=not active,
                )
            )
        return np.concatenate(batches)

    try:
        val = np.arange(len(data["x"])) % 7 == 0
        # The first 256 in the validation split were used for checkpoint choice.
        train = np.flatnonzero(~val)
        test = np.flatnonzero(val)[256:]
        x = data["config"][:, 0]
        a = score(train, False)
        study = summary(a, x[train])
        print(
            "training prior",
            {k: round(v["rate"], 3) for k, v in study.items()},
            flush=True,
        )
        keys = sorted(set(x))
        count = np.array([study[str(int(k))]["n"] for k in keys])
        kept = np.array([study[str(int(k))]["kept"] for k in keys])
        np.savez_compressed(
            args.risk,
            yaw=np.array(keys),
            n=count,
            kept=kept,
            rate=(kept + 2.0) / (count + 4.0),
        )
        b = score(test, False)
        c = score(test, True)
        pair = c[:, 0] - b[:, 0]
        lo, hi = np.quantile(
            np.random.default_rng(9303).choice(pair, (6000, len(test))).mean(1),
            [0.025, 0.975],
        )
        result = {
            "training": study,
            "base": summary(b, x[test]),
            "adaptive": summary(c, x[test]),
            "gained": int((pair > 0).sum()),
            "lost": int((pair < 0).sum()),
            "paired_ci": [float(lo), float(hi)],
            "data": checksum(args.data),
            "net": checksum(args.net),
            "risk": checksum(args.risk),
            "seed": args.seed,
            "steps": args.steps,
        }
        args.out.mkdir(parents=True, exist_ok=True)
        dump(args.out / "metrics.json", result)
        np.savez_compressed(
            args.out / "results.npz", yaw=x[test], baseline=b, adaptive=c
        )
        print(result["base"]["all"], result["adaptive"]["all"], result["paired_ci"])
    finally:
        lab.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=74585181)
    p.add_argument("--data", type=Path, default=WORK / "hold_bank.npz")
    p.add_argument("--net", type=Path, default=WORK / "hold.npz")
    p.add_argument("--out", type=Path, default=OUT / "carry")
    p.add_argument("--jobs", type=int, default=12)
    p.add_argument("--steps", type=int, default=31)
    p.add_argument("--risk", type=Path, default=ROOT / "models/carry_prior.npz")
    main(p.parse_args())
