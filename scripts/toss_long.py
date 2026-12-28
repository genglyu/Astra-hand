"""Paired 20-throw follow-up on new placements. No resets, stop gates or exclusions."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import toss_series as series
from hand import ROOT
from pen_lab import BASE
from pen_protocol import checksum, dump
from toss_eval import Palm, scenarios
from toss_policy import LEN, PRE

NAMES = {"local": "pen_toss_home", "reference": "pen_toss_anchor"}
DST = BASE / "long"


def run(opt):
    models = {k: ROOT / "models" / (name + ".npz") for k, name in NAMES.items()}
    doc = {
        "seed": opt.seed,
        "pairs_per_group": opt.pairs,
        "cycles": opt.number,
        "pre_ms": PRE,
        "period_ms": LEN,
        "policy": {k: checksum(p) for k, p in models.items()},
        "driver": checksum(Path(__file__)),
        "driver_base": checksum(Path(series.__file__)),
        "criterion": "Every catch must be stable and return within 12 mm and 12 degrees of the same original pose. First failure is absorbing for the cumulative counts. No physical reset.",
    }
    opt.folder.mkdir(exist_ok=True, parents=True)
    path = opt.folder / "manifest.json"
    if path.exists():
        assert json.loads(path.read_text()) == doc
    else:
        dump(path, doc)
    start = time.monotonic()
    lab = Palm()
    summary = {}
    n0 = series.NUMBER
    series.NUMBER = opt.number
    try:
        for name, model in models.items():
            dst = opt.folder / name
            dst.mkdir(exist_ok=True)
            net = dict(np.load(model))
            path = dst / "result.json"
            if path.exists() and (dst / "records.npz").exists():
                rows = json.loads(path.read_text())["records"]
            else:
                rows = []
                raw = []
                for group, pair, z, x, seed in scenarios(opt.pairs, opt.seed):
                    keep = pair == 0 and group == "opposite"
                    row, take = series.play(lab, net, z, x, seed, "adaptive", keep)
                    row.update(
                        group=group, pair=pair, sign=int(np.sign(z[1])), z=z, seed=seed
                    )
                    rows.append(row)
                    raw.append((take["pixels"], take["encoders"]))
                    if keep:
                        np.savez_compressed(
                            dst / f"opposite_0_{row['sign']:+d}.npz", **take
                        )
                    if pair % 8 == 0 and z[1] > 0:
                        print(
                            name,
                            group,
                            pair,
                            round(time.monotonic() - start),
                            flush=True,
                        )
                pixels, enc = zip(*raw, strict=True)
                np.savez_compressed(dst / "records.npz", pixels=pixels, encoders=enc)
                dump(path, {"records": rows})
            assert len(rows) == 6 * opt.pairs
            stats = summary[name] = series.aggregate(rows)
            print(
                name,
                stats["all"]["home_consecutive"],
                stats["all"]["retrieved_consecutive"],
                flush=True,
            )
            dump(opt.folder / "metrics.json", summary)
    finally:
        series.NUMBER = n0
        lab.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=731814401)
    ap.add_argument("--pairs", type=int, default=32)
    ap.add_argument("--number", type=int, default=20)
    ap.add_argument("--folder", type=Path, default=DST)
    run(ap.parse_args())
