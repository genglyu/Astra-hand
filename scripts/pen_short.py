"""One continuous attempt with optional balance inference in the first 80 ms.

The 80 ms close is physically identical in the early, late and paired conditions.
The policy receives only the noisy encoders and (delayed) measured camera points.
"""

import argparse
import json
import time
from pathlib import Path

import mujoco as mj
import numpy as np
from hand import ROOT, axis
from pen_balance import EXPOSURES, READS, SPAN, early, estimate
from pen_bench import signed
from pen_judge import EDGE, Trial, air_audit, digest, evaluate
from pen_lab import BASE, U0, configure
from pen_policy import ENC_TIMES, END, FRAME_TIMES, GATES, SETTLE, Attempt, read_camera
from pen_protocol import checksum, dump, protocol
from pen_runtime import replay
from spin import FWD

BAL = ROOT / "models/pen_balance.npz"
OUT = BASE / "early"
SEED = 533646823
COUNTS = {"opposite": 64, "mixed": 64, "in_grip": 64, "stress": 32}


class Short(Trial):
    def run_scored(
        self, probe, z, x, seed, prior=None, *, pre_ms=0, mode="early", frames=False
    ):
        m, d = self.m, self.d
        configure(m, *z, d=d)
        mj.mj_resetData(m, d)
        d.qpos[:] = x[1:30]
        d.qvel[:] = x[30:58]
        rng = np.random.default_rng(seed)
        bias = rng.normal(0.0, 0.00025, 22)
        noise = bias + rng.normal(0.0, 0.00045, (len(ENC_TIMES), 22))
        prime = bias + rng.normal(0.0, 0.00045, (len(READS), 22))
        prime[-1] = noise[0]
        assert np.array_equal(U0, probe["probe"])
        d.ctrl[:] = probe["probe"]
        n = pre_ms + SPAN
        p = np.empty((n, 84))
        pair_at_takeover = None
        for j in range(n):
            mj.mj_step(m, d)
            p[j, :] = np.r_[d.time, d.qpos, d.qvel, d.sensordata]
            if j + 1 == pre_ms:
                pair_at_takeover = self.contacts()[1]
        pair_start = self.contacts()[1]
        q0 = np.vstack([x[1:30], p[:, 1:30]])
        before = q0[pre_ms + READS, :22] + prime
        images = np.stack(
            [self.render(q0, max(0, pre_ms + t), "rgb") for t in EXPOSURES]
        )
        before_px = np.stack([read_camera(a) for a in images])
        # All prelude samples are available before we generate the first motion block.
        first = early(probe, before_px, before)
        use = first if (mode == "early" and prior is None) else prior
        a = Attempt(self.net, use)
        q = np.empty((END + 1, 29))
        q[0] = d.qpos
        v = np.empty((END, 28))
        r = np.empty((END, 26))
        free = np.empty(SETTLE, bool)
        paired = np.empty(SETTLE, bool)
        t = ic = ie = 0
        photos = []
        for gate in GATES:
            assert gate == t
            while ie < len(ENC_TIMES) and ENC_TIMES[ie] <= t:
                j = ENC_TIMES[ie]
                a.joint(j, q[j, :22] + noise[ie])
                ie += 1
            while ic < len(FRAME_TIMES) and (not ic or FRAME_TIMES[ic] + 20 <= t):
                j = FRAME_TIMES[ic]
                rgb = images[-1] if not ic else self.render(q, j, "rgb")
                a.image(j, rgb)
                if frames:
                    photos.append(rgb)
                ic += 1
            for u in a.step(t):
                d.ctrl[:] = u
                for _ in range(2):
                    mj.mj_step(m, d)
                    q[t + 1] = d.qpos
                    v[t] = d.qvel
                    r[t] = d.sensordata
                    if t < SETTLE:
                        free[t], paired[t] = self.contacts()
                    t += 1
        assert t == END and abs(d.time - 0.001 * (END + n)) < 1.0e-8
        assert not (
            any(w.number for w in d.warning)
            or np.any(d.qfrc_applied)
            or np.any(d.xfrc_applied)
        )
        assert np.isfinite(q).all() and np.isfinite(p).all()
        pixels = np.stack([a.rgb_points[j] for j in FRAME_TIMES])
        enc = np.stack([a.encoder[j] for j in ENC_TIMES])
        assert np.array_equal(enc[0], before[-1]) and np.array_equal(
            before_px[-1], pixels[0], equal_nan=True
        )
        cmd = np.vstack(a.commands)
        data = {
            "qpos": q,
            "qvel": v,
            "commands": cmd,
            "audit": r,
            "approach": p,
            "prior": np.nan if use is None else use,
            "start": x,
            "z": z,
            "seed": seed,
            "free": free,
            "pair_contact": paired,
            "pair_start": pair_start,
            "pixels": pixels,
            "encoders": enc,
            "early_pixels": before_px,
            "early_encoders": before,
        }
        if frames:
            data.update(early_rgb=images, rgb=np.stack(photos))
        row = evaluate(data, z)
        # Score all preparation, including the common clamping motion before takeover.
        direction = axis(q0[:, 25:29])
        radius = np.hypot(direction @ FWD, direction[:, 1])
        if pre_ms and not pair_at_takeover:
            row["reasons"].append("unestablished_pair")
        if not pair_start or radius.min() <= 0.08:
            row["reasons"].append("unstable_close")
        if "unestablished_pair" in row["reasons"] or "unstable_close" in row["reasons"]:
            row.update(five=False, success=False, turns=0)
        row.update(air_audit(data, z))
        row.update(
            memory_in=use,
            memory_out=a.next_memory,
            early=first,
            previous=prior,
            accepted_probe=int(np.isfinite(before_px).all((1, 2)).sum()),
            held_policy=a.held,
            pre_ms=pre_ms,
            mode=mode,
            z=z,
            initial_frame=digest(images[0]),
            actions_sha256=digest(cmd),
            hop_success=bool(row["hop"] and row["success"]),
        )
        for which in ["encoders", "pixels"]:
            if which + "_layers" in probe:
                row[which + "_estimate"] = float(
                    estimate(probe, before_px[None], before[None], which)[0]
                )
        return row, data


def stats(rows):
    out = {}
    for group in COUNTS:
        pack = [r for r in rows if r["group"] == group]
        if not pack:
            continue
        v = out[group] = {}
        for mode in ("early", "late"):
            rr = [r for r in pack if r["mode"] == mode]
            if not rr:
                continue
            first = [r for r in rr if not r["index"]]
            m = v[mode] = {"sessions": len(first)}
            for field in ("success", "five", "hop", "hop_success", "slip", "recaught"):
                h = np.asarray([r[field] for r in rr]).reshape(len(first), -1)
                m[field] = h.sum(0).tolist()
                m[field + "_within"] = (
                    np.logical_or.accumulate(h, axis=1).sum(0).tolist()
                )
                m[field + "_pairs"] = (
                    np.logical_or.accumulate(h, axis=1)
                    .reshape(-1, 2, h.shape[1])
                    .all(1)
                    .sum(0)
                    .tolist()
                )
            for name in ("early", "encoders_estimate", "pixels_estimate"):
                valid = [r for r in first if r.get(name) is not None]
                if not valid:
                    continue
                err = np.array([abs(r[name] - r["z"][1]) for r in valid])
                m[name + "_stats"] = {
                    "accepted": len(valid),
                    "mae_mm": float(err.mean()),
                    "p90_mm": float(np.percentile(err, 90)),
                    "direction": sum(r[name] * r["z"][1] > 0 for r in valid),
                }
        if "late" in v:
            a = {
                (r["pair"], r["sign"]): r
                for r in pack
                if r["mode"] == "early" and not r["index"]
            }
            b = {(r["pair"], r["sign"]): r for r in pack if r["mode"] == "late"}
            assert a.keys() == b.keys()
            assert all(
                a[k]["initial_frame"] == b[k]["initial_frame"]
                and a[k]["early"] == b[k]["early"]
                for k in a
            )
            delta = (
                np.array(
                    [int(a[k]["success"]) - int(b[k]["success"]) for k in sorted(a)]
                )
                .reshape(-1, 2)
                .mean(1)
            )
            rng = np.random.default_rng(981439)
            ci = np.percentile(
                rng.choice(delta, (5000, len(delta))).mean(1), [2.5, 97.5]
            )
            v["gain_first"] = {
                "absolute": float(delta.mean()),
                "pair_bootstrap_95": ci.tolist(),
            }
    return out


def bench(opt):
    dst = opt.folder
    dst.mkdir(parents=True, exist_ok=True)
    cfg = protocol(opt.seed, {k: (opt.small or n) for k, n in COUNTS.items()})
    cfg.update(
        conditions=["early all three attempts", "late identical closure first attempt"],
        extra="80 ms closure, before the 240 ms acquisition. No motion reset. Joints observed every 8 ms and three images at -20,20,60 ms during this phase.",
        weights=checksum(opt.model),
        balance=checksum(opt.probe),
        driver=checksum(Path(__file__)),
    )
    path = dst / "protocol.json"
    if path.exists():
        assert json.loads(path.read_text()) == cfg
    else:
        dump(path, cfg)
    net = dict(np.load(opt.model))
    probe = dict(np.load(opt.probe))
    engine = Short(net)
    allrows = []
    begin = time.monotonic()
    try:
        for group in COUNTS:
            saved = dst / (group + ".jsonl")
            archive = dst / (group + ".npz")
            if saved.exists() and archive.exists():
                allrows.extend([json.loads(z) for z in saved.read_text().splitlines()])
                continue
            traces = []
            rows = []
            for case in cfg["cases"]:
                if case["group"] != group:
                    continue
                k = case["pair"]
                for sg in (-1, 1):
                    z = signed(case, sg)
                    prior = None
                    for i, mode in [
                        (0, "late"),
                        (0, "early"),
                        (1, "early"),
                        (2, "early"),
                    ]:
                        keep = k == 0 and mode == "early"
                        row, data = engine.run_scored(
                            probe,
                            z,
                            np.asarray(case["x"][i]),
                            case["seeds"][i],
                            prior,
                            pre_ms=case["pre_ms"][i],
                            mode=mode,
                            frames=keep,
                        )
                        if mode == "early":
                            prior = row["memory_out"]
                        row.update(group=group, pair=k, sign=sg, index=i)
                        rows.append(row)
                        traces.append(
                            tuple(
                                data[key]
                                for key in [
                                    "early_pixels",
                                    "early_encoders",
                                    "pixels",
                                    "encoders",
                                ]
                            )
                        )
                        if keep:
                            np.savez_compressed(
                                dst / f"sample_{group}_{sg:+d}_{i}.npz", **data
                            )
                if (k + 1) % 10 == 0:
                    print(group, k + 1, int(time.monotonic() - begin), flush=True)
            packed = dict(
                zip(
                    ("early_pixels", "early_encoders", "pixels", "encoders"),
                    map(np.stack, zip(*traces, strict=True)),
                    strict=True,
                )
            )
            np.savez_compressed(archive, **packed)
            saved.write_text(
                "".join(json.dumps(v, allow_nan=False) + "\n" for v in rows)
            )
            allrows.extend(rows)
            summary = stats(allrows)
            dump(dst / "metrics.json", summary)
            print(group, summary[group], flush=True)
    finally:
        engine.close()
    dump(dst / "metrics.json", stats(allrows))


def verify(opt):
    folder = opt.folder
    cfg = json.loads((folder / "protocol.json").read_text())
    assert cfg["driver"] == checksum(Path(__file__))
    assert cfg["balance"] == checksum(opt.probe) and cfg["weights"] == checksum(
        opt.model
    )
    net = dict(np.load(opt.model))
    probe = dict(np.load(opt.probe))
    rows = []
    for group in COUNTS:
        pack = [
            json.loads(r)
            for r in (folder / (group + ".jsonl")).read_text().splitlines()
        ]
        data = dict(np.load(folder / (group + ".npz")))
        previous = None
        for j, row in enumerate(pack):
            if row["index"] == 0:
                previous = None
            pred = early(probe, data["early_pixels"][j], data["early_encoders"][j])
            assert pred == row["early"] and row["previous"] == previous
            init = pred if row["mode"] == "early" and previous is None else previous
            cmd, memory, _ = replay(
                net, data["pixels"][j], data["encoders"][j], init, extracted=True
            )
            assert (
                row["memory_in"] == init
                and row["memory_out"] == memory
                and digest(cmd) == row["actions_sha256"]
            )
            if row["mode"] == "early":
                previous = memory
        rows.extend(pack)
    assert stats(rows) == json.loads((folder / "metrics.json").read_text())
    dump(
        folder / "verified.json",
        {
            "sensor_replays": len(rows),
            "sha256": checksum(opt.model),
            "balance": checksum(opt.probe),
        },
    )
    print("replayed", len(rows), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--model", type=Path, default=EDGE)
    ap.add_argument("--probe", type=Path, default=BAL)
    ap.add_argument("--folder", type=Path, default=OUT)
    ap.add_argument("--small", type=int, default=0)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    (verify if args.verify else bench)(args)
