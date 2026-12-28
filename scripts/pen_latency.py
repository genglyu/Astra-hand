"""Validate timed reindexing and motion prediction at an extra 40 ms camera delay."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from hand import ROOT
from pen_bench import signed
from pen_judge import EDGE, digest
from pen_lab import BASE
from pen_live import Live, replay
from pen_protocol import checksum, dump, protocol
from pen_shift import report

PREDICTOR = ROOT / "models/pen_delay.npz"
DST = BASE / "timing"


def bench(opt):
    folder = opt.folder
    folder.mkdir(exist_ok=True, parents=True)
    plan = protocol(opt.seed, {"opposite": opt.pairs, "mixed": opt.pairs})
    plan.update(
        conditions=["nominal", "stale", "aligned", "forecast"],
        extra="Each delayed policy receives the identical exposure times, 40 ms earlier than the usual exposures (60 ms total delay). Stale assumes 20 ms, aligned inserts missing values, forecast predicts the missing value.",
        model=checksum(EDGE),
        forecast=checksum(PREDICTOR),
        driver=[
            checksum(ROOT / "scripts" / (s + ".py"))
            for s in ("pen_live", "pen_delay", "pen_latency")
        ],
    )
    path = folder / "protocol.json"
    if path.exists():
        assert plan == json.loads(path.read_text())
    else:
        dump(path, plan)
    net = dict(np.load(EDGE))
    forecast = dict(np.load(PREDICTOR))
    rig = Live(net)
    summary = {}
    tic = time.monotonic()
    count = 0
    try:
        for mode in plan["conditions"]:
            dst = folder / (mode + ".jsonl")
            src = folder / (mode + ".npz")
            if dst.exists() and src.exists():
                rows = [json.loads(r) for r in dst.read_text().splitlines()]
            else:
                rows = []
                inputs = []
                for case in plan["cases"]:
                    for sign in [-1, 1]:
                        prior = None
                        z = signed(case, sign)
                        for i in range(3):
                            score, data = rig.play(
                                z,
                                np.asarray(case["x"][i]),
                                case["seeds"][i],
                                prior,
                                mode,
                                forecast,
                            )
                            prior = score["memory_out"]
                            score.update(
                                mode=mode,
                                z=z,
                                sign=sign,
                                group=case["group"],
                                pair=case["pair"],
                                index=i,
                            )
                            rows.append(score)
                            inputs.append((data["pixels"], data["encoders"]))
                p, q = zip(*inputs, strict=True)
                np.savez_compressed(src, pixels=p, encoders=q)
                dst.write_text(
                    "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows)
                )
            with np.load(src) as f:
                pixels = f["pixels"]
                encoders = f["encoders"]
            prior = None
            for j, row in enumerate(rows):
                if not row["index"]:
                    prior = None
                assert row["memory_in"] == prior
                u, prior = replay(net, forecast, mode, pixels[j], encoders[j], prior)
                assert digest(u) == row["actions_sha256"] and prior == row["memory_out"]
                count += 1
            summary[mode] = report(rows)
            if mode == "forecast":
                err = np.array([r["forecast_error_px"] for r in rows], float)
                summary["pixel_errors"] = {
                    "valid": np.isfinite(err).sum(0).tolist(),
                    "p50": np.nanmedian(err, 0).tolist(),
                    "p90": np.nanpercentile(err, 90, axis=0).tolist(),
                }
            if (
                opt.pairs == 16
                and opt.seed == 17002383
                and mode in ("nominal", "stale")
            ):
                path = BASE / "mismatch" / (mode + ".jsonl")
                if path.exists():
                    old = [json.loads(v) for v in path.read_text().splitlines()]
                    assert all(
                        a["actions_sha256"] == b["actions_sha256"]
                        for a, b in zip(old, rows, strict=True)
                    )
            print(mode, summary[mode]["all"], round(time.monotonic() - tic), flush=True)
            summary["verified_sensor_replays"] = count
            dump(folder / "metrics.json", summary)
    finally:
        rig.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=17002383)
    ap.add_argument("--folder", type=Path, default=DST)
    bench(ap.parse_args())
