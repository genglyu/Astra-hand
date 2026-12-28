"""Prospective action selection before any release, with a matched alternative.

The actual 340 ms prefix is rendered once. Decide using its signals only.
Replay the identical prefix to keep the established evaluator unchanged.
After executing the chosen policy, run the other one for paired analysis.
"""

import argparse
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mujoco as mj
import numpy as np
import toss_recheck
from hand import ROOT
from pen_audit import load, read
from pen_crosscheck import Verify
from pen_judge import digest
from pen_lab import BASE, configure, plant
from pen_protocol import checksum, dump
from pen_stats import linked_contrasts, throws
from toss_decide import CAM, ENC, OPTIONS, select
from toss_eval import Palm
from toss_field import Screen, cases
from toss_hold import replay
from toss_lab import SHIFT, SIDE
from toss_policy import PRE, READY, from_image
from toss_series import aggregate
from toss_shift import fault

FROZEN = {k: ROOT / f"models/pen_toss_{k}.npz" for k in OPTIONS}
DECIDE = ROOT / "models/pen_toss_decide.npz"


def disturbance(deg):
    def apply(m, base, rig, seed, mode):
        assert mode == "combined"
        timing = fault(m, base, rig, seed, mode)
        a = np.deg2rad(deg)
        down = m.opt.gravity[1:].copy()
        m.opt.gravity[:] = (
            9.81 * np.r_[-np.cos(a), np.sin(a) * down / np.linalg.norm(down)]
        )
        return timing

    return apply


def settle(lab, orig, z, x, s, condition):
    m, d = lab.m, lab.d
    condition(m, orig, lab.rig, s + 75, "combined")
    configure(m, *z, d=d)
    mj.mj_resetData(m, d)
    d.qpos[:] = x[1:30]
    history = np.empty((PRE + 1, 29))
    history[0] = d.qpos
    for j in range(PRE):
        d.ctrl[:] = READY
        mj.mj_step(m, d)
        history[j + 1] = d.qpos
    assert abs(d.time - PRE * 0.001) < 1e-9 and not any(w.number for w in d.warning)
    rgb = np.array(
        [
            lab.rig.renderer.image(
                history[t], SIDE, shift=SHIFT + lab.rig.shift, dense=True
            )[0].copy()
            for t in CAM
        ]
    )
    rng = np.random.default_rng(s)
    bias = rng.normal(0.0, 0.00025, 22)
    noise = np.random.default_rng(s + 37).normal(0, 0.00045, (len(ENC), 22))
    noise[-1] = rng.normal(0, 0.00045, 22)
    return history, rgb, history[ENC, :22] + bias + noise


def take(lab, orig, condition, nets, selector, g, i, z, x, s, folder, archive):
    prefix, rgb, enc = settle(lab, orig, z, x, s, condition)
    px = np.stack([from_image(im) for im in rgb])
    selected, confidence, c = select(selector, px, enc, extracted=True)
    other = next(name for name in OPTIONS if name != selected)
    case = {
        "group": g,
        "pair": i,
        "sign": int(np.sign(z[1])),
        "seed": s,
        "z": z,
        "choice": selected,
        "score": confidence,
        "estimate": c,
        "start": digest(prefix),
        "frame": digest(rgb[0]),
    }
    signals = {"pre_p": px, "pre_e": enc}
    if archive:
        np.savez_compressed(
            folder / f"ready_{case['sign']:+d}.npz", rgb=rgb, encoders=enc
        )
    for name in (selected, other):
        row, t = toss_recheck.run_trial(
            lab, orig, nets[name], z, x, s, "combined_feedback", True
        )
        assert np.array_equal(t["qpos"][: PRE + 1], prefix)
        assert np.array_equal(t["rgb"][0, 0], rgb[-1])
        assert np.array_equal(t["encoders"][0, 0], enc[-1])
        row.update(group=g, pair=i, sign=case["sign"])
        case[name] = row
        for k in ("pixels", "encoders"):
            signals[name + "_" + k] = t[k]
        if archive:
            np.savez_compressed(folder / f"{name}_{case['sign']:+d}.npz", **t)
    return case, signals


def assess(records):
    chosen = [r[r["choice"]] for r in records]
    options = {k: [r[k] for r in records] for k in OPTIONS}
    metrics = {k: aggregate(rows) for k, rows in {**options, "chosen": chosen}.items()}
    versus = {k: linked_contrasts(rows, chosen, throws) for k, rows in options.items()}
    n = len(records)
    ok = np.array([throws(r)["all_home"] for r in chosen])
    risk = np.array([r["score"] for r in records])
    y = np.array([r["z"][1] for r in records])
    est = np.array([r["estimate"] for r in records])
    oracle = np.any(
        [[throws(r)["all_home"] for r in options[k]] for k in OPTIONS], axis=0
    )
    summary = {
        "count": n,
        "choice_counts": {k: sum(r["choice"] == k for r in records) for k in OPTIONS},
        "pre_release_correct": int((est * y > 0).sum()),
        "mae_mm": float(np.mean(abs(est - y))),
        "either_success_diagnostic_only": int(oracle.sum()),
        "confidence_bins": {},
    }
    for cutoff in (0, 0.8, 0.9, 0.95):
        sel = risk >= cutoff
        summary["confidence_bins"][str(cutoff)] = {
            "accepted": int(sel.sum()),
            "home5": int(ok[sel].sum()),
            "failures_deferred": int((~ok & ~sel).sum()),
            "successes_deferred": int((ok & ~sel).sum()),
        }
    return {"metrics": metrics, "vs_fixed": versus, "summary": summary}


def audit(folder, test, nets, selector, condition):
    rows = read(folder / "outcomes.json")["records"]
    signals = load(folder / "sensors.npz")
    for j, r in enumerate(rows):
        name, s, c = select(
            selector, signals["pre_p"][j], signals["pre_e"][j], extracted=True
        )
        assert (name, s, c) == (r["choice"], r["score"], r["estimate"])
        sign = r["sign"]
        sample = r["pair"] == 0 and r["group"] == "opposite"
        if sample:
            a = load(folder / f"ready_{sign:+d}.npz")
            assert select(selector, a["rgb"], a["encoders"]) == (name, s, c)
        for k in OPTIONS:
            u = replay(
                nets[k],
                signals[k + "_pixels"][j],
                signals[k + "_encoders"][j],
                delay=True,
                extracted=True,
            )
            assert digest(u) == r[k]["action_hash"]
            if sample:
                t = load(folder / f"{k}_{sign:+d}.npz")
                assert np.array_equal(
                    u, replay(nets[k], t["rgb"], t["encoders"], delay=True)
                )
                assert np.array_equal(t["commands"], u)
                condition(
                    test.m, test.ref, SimpleNamespace(), r["seed"] + 75, "combined"
                )
                test.physics(t)
    return assess(rows)


def evaluate(opt):
    root = opt.folder
    root.mkdir(exist_ok=True, parents=True)
    nets = {k: load(f) for k, f in FROZEN.items()}
    selector = load(opt.selector)
    cfg = {
        "seed": opt.seed,
        "pairs_per_design": opt.pairs,
        "degrees": [5, 8],
        "selector": checksum(opt.selector),
        "choices": {k: checksum(f) for k, f in FROZEN.items()},
        "runner": checksum(Path(__file__)),
        "frames_ms": CAM.tolist(),
        "joints_ms": ENC.tolist(),
        "selection_ms": PRE,
        "description": "A single decision before release. Identical disturbance, prelude and sensor noise for selected and matched alternative. Four gates on each of five throws. No rejected trial counted as a catch.",
    }
    for k in OPTIONS:
        assert str(selector["sha_" + k]) == cfg["choices"][k]
    path = root / "protocol.json"
    if path.is_file():
        assert read(path) == cfg
    else:
        dump(path, cfg)
    test = Verify()
    orig = plant()
    lab = Palm()
    lab.rig = Screen(lab.rig)
    lab.rig.mask = "feedback"
    t0 = time.monotonic()
    out = {}
    try:
        for deg in cfg["degrees"]:
            dst = root / str(deg)
            dst.mkdir(exist_ok=True)
            condition = disturbance(deg)
            if not (
                (dst / "outcomes.json").exists() and (dst / "sensors.npz").exists()
            ):
                rows = []
                batches = []
                with patch.object(toss_recheck, "fault", condition):
                    for g, i, z, x, s in cases(opt.pairs, opt.seed):
                        case, stream = take(
                            lab,
                            orig,
                            condition,
                            nets,
                            selector,
                            g,
                            i,
                            z,
                            x,
                            s,
                            dst,
                            g == "opposite" and not i,
                        )
                        rows.append(case)
                        batches.append(stream)
                        if not i and z[1] < 0:
                            print(deg, g, round(time.monotonic() - t0), flush=True)
                dump(dst / "outcomes.json", {"records": rows})
                np.savez_compressed(
                    dst / "sensors.npz",
                    **{k: [a[k] for a in batches] for k in batches[0]},
                )
            result = out[str(deg)] = audit(dst, test, nets, selector, condition)
            print(
                deg,
                {k: v["all"]["home_consecutive"] for k, v in result["metrics"].items()},
                result["summary"],
                flush=True,
            )
            dump(root / "metrics.json", out)
    finally:
        lab.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=79908491)
    p.add_argument("--pairs", type=int, default=32)
    p.add_argument("--folder", type=Path, default=BASE / "selection")
    p.add_argument("--selector", type=Path, default=DECIDE)
    evaluate(p.parse_args())
