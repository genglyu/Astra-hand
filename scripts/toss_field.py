"""Matched out-of-sample slope, inertia and occlusion challenges after policy selection."""

import argparse
import time
from pathlib import Path

import numpy as np
from hand import ROOT
from pen_crosscheck import Verify, load, read
from pen_judge import digest
from pen_lab import BASE, plant
from pen_protocol import checksum, dump
from pen_stats import compare, throws
from toss_eval import Palm, scenarios
from toss_hold import TIMES, replay
from toss_lab import project
from toss_policy import LEN, PRE
from toss_recheck import run_trial
from toss_series import aggregate
from toss_shift import WithMount

FOLDER = BASE / "field"
WEIGHT = ROOT / "models/pen_toss_chain.npz"
MODES = ("base", "feedback", "partial", "missing")
GROUPS = ("opposite", "mixed", "stress", "center", "ends")


def cases(n, seed):
    yield from scenarios(n, seed)
    for b in ("center", "ends"):
        for g, i, z, x, s in scenarios(n, seed + 70522):
            if g != "opposite":
                continue
            yield b, i, [*z[:3], 4.0 / 7] + ([54.0] if b == "ends" else []), x, s


class Screen(WithMount):
    """Obstacles and blackout affect only the RGB signal. Never inspect pose."""

    def image(self, *args, **kwargs):
        i = self.tick % len(TIMES)
        k = self.tick // len(TIMES)
        a, d = super().image(*args, **kwargs)
        if i in (2, 3, 4) and self.mask in ("partial", "missing"):
            if self.mask == "missing":
                a.fill(0)
            else:
                # Unrelated to the object's position. Cross one end of the work
                # area, alternating sides, at each launch.
                center = (
                    108 + 30 * (i - 2) if k % 2 == 0 else 338 - 30 * (i - 2)
                ) + self.shift_px
                a[:, center - 18 : center + 18] = 95
        return a, d


def trial(rig, original, net, mode, z, x, s, save):
    rig.rig.mask = mode
    rig.rig.shift_px = int(np.random.default_rng(s + 477).integers(-16, 17))
    kind = "base" if mode == "base" else "feedback"
    r, d = run_trial(rig, original, net, z, x, s, "combined_" + kind, True)
    # This diagnostic runs only after all actions have executed.
    idx = PRE + np.arange(5)[:, None] * LEN + TIMES
    q = d["qpos"][idx].copy()
    q[:, :, 22:25] -= rig.rig.shift
    true = project(q)
    p = d["pixels"]
    valid = np.isfinite(p).all((2, 3))
    diff = np.linalg.norm(p - true, axis=-1).max(-1)
    forward = true[:, :, 1] - true[:, :, 0]
    estimated = p[:, :, 1] - p[:, :, 0]
    inverted = (forward * estimated).sum(2) < 0
    r.update(
        mode=mode,
        valid_count=int(valid.sum()),
        inverted=int(inverted.sum()),
        over3=int((diff > 3.0).sum()),
        image_hash=digest(d["rgb"][0, 0]),
        probe_hash=digest(d["qpos"][: PRE + 1]),
        late_valid=int(valid[:, 2:5].sum()),
    )
    trace = {"pixels": p, "encoders": d["encoders"], "diagnostic_error": diff}
    if save:
        trace.update(d)
    return r, trace


def diagnostics(rows, e):
    assert not np.isinf(e).any()
    ok = np.isfinite(e)
    assert ok.sum() == sum(r["valid_count"] for r in rows)
    val = e[ok]
    return {
        "exposures": int(e.size),
        "accepted": int(ok.sum()),
        "challenge_frames": int(e[:, :, 2:5].size),
        "challenge_accepted": int(ok[:, :, 2:5].sum()),
        "p50_px": float(np.median(val)),
        "p99_px": float(np.percentile(val, 99)),
        "max_px": float(val.max()),
        "max_endpoint_error_above3px": sum(r["over3"] for r in rows),
        "reversed_endpoint_order": sum(r["inverted"] for r in rows),
    }


def bench(opt):
    dst = opt.folder
    dst.mkdir(exist_ok=True, parents=True)
    modes = opt.mode or list(MODES)
    protocol = {
        "seed": opt.seed,
        "per_group": opt.pairs,
        "groups": list(GROUPS),
        "model": checksum(opt.model),
        "modes": modes,
        "runner": checksum(Path(__file__)),
        "base_trial": checksum(ROOT / "scripts/toss_recheck.py"),
        "policy": checksum(ROOT / "scripts/toss_hold.py"),
        "times": TIMES.tolist(),
        "duration": PRE + 5 * LEN,
        "description": "Fresh paired placements. Five throws on the same free body. 5 degree tilt, 6 ms motor lag, 7% drive gain variation, 1 mm camera shift and 4 ms contact constant. Partial masks a moving 36 pixel strip. Missing drops three frames. Both impair 60/100/140 ms every throw. Two alternative inertias matched to one another. Only RGB fits and joint samples at run time.",
    }
    f = dst / "protocol.json"
    if f.exists():
        assert protocol == read(f)
    else:
        dump(f, protocol)
    rig = Palm()
    rig.rig = Screen(rig.rig)
    orig = plant()
    test = Verify()
    net = load(opt.model)
    start = time.monotonic()
    results = {}
    seen = {}
    first = None
    try:
        for mode in modes:
            folder = dst / mode
            folder.mkdir(exist_ok=True)
            f = folder / "rows.json"
            traces = folder / "records.npz"
            if f.exists() and traces.exists():
                rows = read(f)["records"]
            else:
                rows = []
                pack = []
                for g, i, z, x, s in cases(opt.pairs, opt.seed):
                    retain = g == "opposite" and i == 0
                    row, d = trial(rig, orig, net, mode, z, x, s, retain)
                    row.update(group=g, pair=i, sign=int(np.sign(z[1])))
                    rows.append(row)
                    pack.append((d["pixels"], d["encoders"], d["diagnostic_error"]))
                    if retain:
                        np.savez_compressed(
                            folder / f"opposite_{row['sign']:+d}.npz", **d
                        )
                    if not i and z[1] < 0:
                        print(mode, g, round(time.monotonic() - start), flush=True)
                dump(f, {"records": rows})
                a, b, c = zip(*pack, strict=True)
                np.savez_compressed(traces, pixels=a, encoders=b, diagnostic_error=c)
            assert len(rows) == opt.pairs * 2 * len(GROUPS)
            data = load(traces)
            kind = "base" if mode == "base" else "feedback"
            for i, r in enumerate(rows):
                u = replay(
                    net,
                    data["pixels"][i],
                    data["encoders"][i],
                    kind,
                    True,
                    extracted=True,
                )
                assert digest(u) == r["action_hash"]
                if r["group"] == "opposite" and r["pair"] == 0:
                    d = load(folder / f"opposite_{r['sign']:+d}.npz")
                    assert np.array_equal(
                        replay(net, d["rgb"], d["encoders"], kind, True), u
                    )
                    assert np.array_equal(u, d["commands"])
                    test.physics(d, "combined", r["seed"])
            matched = [(r["image_hash"], r["probe_hash"]) for r in rows]
            if first is not None:
                assert first == matched
            first = matched
            if mode == "feedback" and "base" in seen:
                for a, b in zip(seen["base"], rows, strict=True):
                    assert a["first_segment"] == b["first_segment"]
            seen[mode] = rows
            result = aggregate(rows)
            result["vision"] = diagnostics(rows, data["diagnostic_error"])
            result["sensor_sessions"] = len(rows)
            results[mode] = result
            print(mode, result["all"]["home_consecutive"], result["vision"], flush=True)
            dump(dst / "metrics.json", results)
        if "feedback" in seen:
            dump(
                dst / "contrasts.json",
                {
                    m: compare(seen["feedback"], r, throws, False)
                    for m, r in seen.items()
                    if m != "feedback"
                },
            )
    finally:
        rig.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=90746167)
    p.add_argument("--pairs", type=int, default=24)
    p.add_argument("--folder", type=Path, default=FOLDER)
    p.add_argument("--model", type=Path, default=WEIGHT)
    p.add_argument("--mode", action="append", choices=MODES)
    bench(p.parse_args())
