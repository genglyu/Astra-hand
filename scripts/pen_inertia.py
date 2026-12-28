"""Same shape, mass, signed COM and surface friction. Independently vary inertia."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from hand import ROOT
from pen_bench import signed
from pen_lab import BASE, configure, plant
from pen_protocol import checksum, dump, protocol
from pen_short import BAL, EDGE, Short, stats
from toss_eval import Palm
from toss_lab import grasp
from toss_series import NUMBER, play

HOME = ROOT / "models/pen_toss_anchor.npz"
DST = BASE / "inertia"
BUILDS = ("catalog", "center", "ends")


def layout(z, build):
    if build == "catalog":
        return z
    props = [*z[:3], 4 / 7]
    if build == "ends":
        props.append(54.0)
    return props


def proof():
    m = plant()
    out = {}
    for b in BUILDS:
        for s in (-1, 1):
            z = layout([14.0, 14.0 * s, 0.7, 2.0 / 7], b)
            configure(m, *z)
            a = plant(*z)
            for field in ("mass", "inertia", "ipos", "iquat"):
                np.testing.assert_allclose(
                    getattr(a.body("pen"), field),
                    getattr(m.body("pen"), field),
                    rtol=1.0e-12,
                    atol=1.0e-14,
                )
        out[b] = a.body("pen").inertia.tolist()
    return out


def palm_stat(seq):
    out = {}
    for group in ("opposite", "mixed"):
        a = [r for r in seq if r["group"] == group]
        v = np.array([[t["home"] for t in r["throws"]] for r in a])
        h = np.array([[t["retrieved"] for t in r["throws"]] for r in a])
        out[group] = {
            "count": len(a),
            "five": np.logical_and.accumulate(v, 1).sum(0).tolist(),
            "retained": np.logical_and.accumulate(h, 1).sum(0).tolist(),
            "angle_median": float(np.median([r["throws"][0]["turn_deg"] for r in a])),
            "return_p90_mm": float(
                np.percentile([r["throws"][-1]["distance_mm"] for r in a], 90)
            ),
        }
    return out


def run(opt):
    root = opt.folder
    root.mkdir(parents=True, exist_ok=True)
    plan = protocol(opt.seed, {"opposite": opt.pairs, "mixed": opt.pairs})
    plan.update(
        driver=checksum(Path(__file__)),
        builds=list(BUILDS),
        models={f.stem: checksum(f) for f in [opt.spin, opt.probe, opt.home]},
        moments_kg_m2=proof(),
        conditions=[
            "Early balance with 3 attempts",
            f"Palm up, {NUMBER} throws without resets",
        ],
        extra="catalog uses the original internal ballast. center and ends have the same 4/7 total ballast fraction, at c/f or distributed between -54 and +54 mm, respectively. Appearance, COM, initial conditions, noise and friction are matched across builds.",
    )
    rng = np.random.default_rng(opt.seed + 10)
    for case in plan["cases"]:
        case["palm"] = grasp(rng, 1)[0].tolist()
    path = root / "protocol.json"
    if path.exists():
        assert json.loads(path.read_text()) == plan
    else:
        dump(path, plan)
    rig = Short(dict(np.load(opt.spin)))
    probe = dict(np.load(opt.probe))
    home = dict(np.load(opt.home))
    hand = Palm()
    report = {}
    tic = time.monotonic()
    try:
        for build in BUILDS:
            dst = root / build
            dst.mkdir(exist_ok=True)
            if (dst / "records.npz").exists() and (dst / "rows.json").exists():
                old = json.loads((dst / "rows.json").read_text())
                rows = old["spin"]
                records = old["toss"]
            else:
                rows = []
                records = []
                inputs = []
                palm = []
                for case in plan["cases"]:
                    group, k = case["group"], case["pair"]
                    for sign in [-1, 1]:
                        z = layout(signed(case, sign), build)
                        prior = None
                        for i in range(3):
                            score, trace = rig.run_scored(
                                probe,
                                z,
                                np.asarray(case["x"][i]),
                                case["seeds"][i],
                                prior,
                            )
                            prior = score["memory_out"]
                            score.update(group=group, pair=k, sign=sign, index=i)
                            rows.append(score)
                            inputs.append(
                                tuple(
                                    trace[t]
                                    for t in [
                                        "pixels",
                                        "encoders",
                                        "early_pixels",
                                        "early_encoders",
                                    ]
                                )
                            )
                        score, trace = play(
                            hand,
                            home,
                            z,
                            np.asarray(case["palm"]),
                            case["seeds"][0],
                            "adaptive",
                        )
                        score.update(group=group, pair=k, sign=sign, z=z)
                        records.append(score)
                        palm.append((trace["pixels"], trace["encoders"]))
                    if k % 8 == 0:
                        print(
                            build, group, k, round(time.monotonic() - tic), flush=True
                        )
                dump(dst / "rows.json", {"spin": rows, "toss": records})
                np.savez_compressed(
                    dst / "records.npz",
                    **dict(
                        zip(
                            (
                                "pixels",
                                "encoders",
                                "early_pixels",
                                "early_encoders",
                                "toss_pixels",
                                "toss_encoders",
                            ),
                            [*zip(*inputs, strict=True), *zip(*palm, strict=True)],
                            strict=True,
                        )
                    ),
                )
            assert len(rows) == opt.pairs * 12 and len(records) == opt.pairs * 4
            digests = [r["initial_frame"] for r in rows]
            if build == BUILDS[0]:
                reference = digests
            assert digests == reference
            out = report[build] = {"spin": stats(rows), "toss": palm_stat(records)}
            dump(root / "metrics.json", report)
            print(
                build,
                [
                    (g, b["early"]["success_within"], out["toss"][g]["five"])
                    for g, b in out["spin"].items()
                ],
                flush=True,
            )
    finally:
        rig.close()
        hand.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=4719592)
    p.add_argument("--pairs", type=int, default=24)
    p.add_argument("--spin", type=Path, default=EDGE)
    p.add_argument("--probe", type=Path, default=BAL)
    p.add_argument("--home", type=Path, default=HOME)
    p.add_argument("--folder", type=Path, default=DST)
    run(p.parse_args())
