"""Physical low-toss trials. Estimate free-flight information offline, never as control input."""

import argparse
import json
from collections import Counter
from hashlib import sha256

import mujoco as mj
import numpy as np
from demo import check_commands
from flight_estimator import balance, measure
from hand import ROOT
from optics import RIG, Renderer
from pen_judge import joints
from pen_lab import BASE, FRAC, WORK, configure, plant
from spin import SPEED
from toss_lab import SHIFT, SIDE, grasp, return_errors, score
from toss_policy import GATE, LEN, LENS, OBS, PRE, READY, from_image, policy

OUT = BASE / "recovery"
GRAVITY = RIG[SIDE].basis @ np.array([-9810.0, 0.0, 0.0])
TIMES = np.arange(20, 241, 10)


class Palm:
    def __init__(self):
        self.m = m = plant()
        m.opt.gravity[:] = [-9.81, 0.0, 0.0]
        self.d = mj.MjData(m)
        self.rig = Renderer()
        self.obj = m.geom("barrel").id

    def close(self):
        self.rig.close()

    def run(self, net, z, x, seed, mode="adaptive", estimate=True, retain=False):
        m, d = self.m, self.d
        rng = np.random.default_rng(seed)
        configure(m, *z, d=d)
        mj.mj_resetData(m, d)
        d.qpos[:] = x[1:30]
        s = np.empty((PRE + LEN, 58))
        r = np.empty((len(s), 26))
        free = np.empty(len(s), bool)
        enc_bias = rng.normal(0.0, 0.00025, 22)
        tick = 0

        def drive(block):
            nonlocal tick
            for target in block:
                d.ctrl[:] = target
                for _ in range(2):
                    mj.mj_step(m, d)
                    s[tick, 0] = d.time
                    s[tick, 1:30] = d.qpos
                    s[tick, 30:] = d.qvel
                    r[tick] = d.sensordata
                    free[tick] = not np.any(d.contact.geom == self.obj)
                    tick += 1

        frames = {}

        def frame(t):
            if t not in frames:
                assert t + PRE <= tick
                frames[t] = self.rig.image(
                    s[PRE + t - 1, 1:30], SIDE, shift=SHIFT, dense=True
                )[0]
            return frames[t]

        def infer(stage, exposures):
            points = np.stack([from_image(frame(t)) for t in exposures])[None]
            enc = d.qpos[:22] + enc_bias + rng.normal(0.0, 0.00045, 22)
            if mode == "blind_return" and stage == "receive":
                points[:, 1:] = np.nan
                enc = READY
            return policy(net, points, enc[None], stage)[0]

        u = np.tile(READY, (PRE // 2, 1))
        drive(u)
        u0 = infer("lift", OBS[:1])
        drive(u0)
        assert tick == PRE + GATE
        u1 = infer("receive", OBS)
        if mode == "passive":
            u1[:] = READY
        drive(u1)
        cmd = np.vstack([u, u0, u1])
        assert tick == len(s) and abs(d.time - 0.001 * tick) < 1.0e-8
        assert not (np.any(d.qfrc_applied) or np.any(d.xfrc_applied))
        assert not any(w.number for w in d.warning)
        q = np.vstack([x[1:30], s[:, 1:30]])
        _, detail = score(
            s[None, PRE:],
            r[None, PRE:],
            np.asarray(z)[None],
            free=free[None, PRE:],
            rotation=40.0,
        )
        flags = detail[0]
        valid = check_commands(joints(), cmd.repeat(2, axis=0), q) == 0
        speed = float((abs(s[:, 30:52]) / SPEED).max())
        depth = float(-r[:, 0].min() * 1000)
        ready = (r[PRE - 60 : PRE, 1] > 0.005).mean() > 0.8 and r[0, 0] >= -1.0e-7
        eligible = bool(ready and valid and speed <= 1.0 and depth < 1.3)
        beg = int(flags[17]) + 1
        end = int(flags[18]) + 1
        out = {
            "ready": bool(ready),
            "valid_command": valid,
            "eligible": eligible,
            "flight_ms": int(flags[5]),
            "start_ms": beg,
            "end_ms": end,
            "axis_degrees": float(flags[6]),
            "rise_mm": float(flags[7]),
            "fall_mm": float(flags[8]),
            "drift_mm": float(flags[9]),
            "support": float(flags[11]),
            "com_mm": flags[12:15].tolist(),
            "tossed": bool(flags[2] and eligible),
            "retrieved": bool(flags[1] and eligible),
            "forty_deg_retrieved": bool(flags[0] and eligible),
            "speed": speed,
            "depth_mm": depth,
            "caught_in_start_region": bool(
                flags[1] and eligible and abs(s[-1, 25] - 0.134) < 0.020
            ),
            "camera_good": sum(
                int(np.isfinite(from_image(frame(t))).all()) for t in OBS
            ),
            "lift_digest": sha256(u0.tobytes()).hexdigest(),
        }
        dist, angle = return_errors(q[PRE], q[-1])
        out.update(
            return_mm=float(dist),
            return_angle_deg=float(angle),
            home=bool(out["retrieved"] and dist < 12 and angle < 12),
        )
        if estimate:
            # Give identification the true no-contact interval as a favourable
            # upper bound. This is run after the full, already scored catch.
            times = TIMES[(TIMES > beg) & (TIMES < end)]
            fits = np.full((len(times), 6), np.nan)
            for i, t in enumerate(times):
                p = measure(frame(t), LENS)
                if p is not None:
                    fits[i] = p
            for hz in (25, 50, 100):
                mask = (times - 20) % (1000 // hz) == 0
                fit = balance(times[mask], fits[mask], GRAVITY)
                out["estimate_" + str(hz)] = fit[0] if fit else None
                out["usable_" + str(hz)] = int(np.isfinite(fits[mask]).all(1).sum())
        data = {}
        if retain:
            data = {
                "qpos": q,
                "sensors": r,
                "commands": cmd,
                "free": free,
                "z": np.array(z),
                "v": s[:, 30:],
                "rgb": np.stack([frame(t) for t in OBS]),
                "seed": seed,
            }
        return out, data


def scenarios(count, seed):
    rng = np.random.default_rng(seed)
    for group in ("opposite", "mixed", "stress"):
        for k in range(count):
            if group == "opposite":
                props = [14.0, 14.0, 0.70, FRAC]
            else:
                bounds = (
                    [(10.5, 17.5), (1.0, 15.7), (0.52, 0.88), (0.282, 0.333)]
                    if group == "mixed"
                    else [(8.0, 22.0), (1.0, 18.0), (0.35, 1.05), (0.322, 0.45)]
                )
                props = [float(rng.uniform(a, b)) for a, b in bounds]
            x = grasp(rng, 1, 1.35 if group == "stress" else 1.0)[0]
            noise = int(rng.integers(2**31))
            for sign in (-1, 1):
                z = [props[0], sign * props[1], props[2], props[3]]
                yield group, k, z, x, noise


def stats(rows):
    result = {}
    for key in sorted({r["group"] + "/" + r["mode"] for r in rows}):
        sel = [r for r in rows if r["group"] + "/" + r["mode"] == key]
        s = result[key] = {"cases": len(sel)}
        for metric in (
            "ready",
            "eligible",
            "tossed",
            "retrieved",
            "forty_deg_retrieved",
            "caught_in_start_region",
            "home",
        ):
            s[metric] = sum(r[metric] for r in sel)
        for metric in (
            "flight_ms",
            "axis_degrees",
            "rise_mm",
            "fall_mm",
            "drift_mm",
            "camera_good",
            "return_mm",
            "return_angle_deg",
        ):
            s["median_" + metric] = float(np.median([r[metric] for r in sel]))
        for hz in ("25", "50", "100"):
            if "usable_" + hz not in sel[0]:
                continue
            usable = [r for r in sel if r["estimate_" + hz] is not None]
            s[hz + "_Hz"] = {
                "available": len(usable),
                "correct_sign_and_retrieved": sum(
                    r["estimate_" + hz] * r["z"][1] > 0 and r["retrieved"]
                    for r in usable
                ),
                "frames": dict(sorted(Counter(r["usable_" + hz] for r in sel).items())),
            }
    return result


def bench(net, pairs, seed, dst, modes):
    dst.mkdir(exist_ok=True, parents=True)
    engine = Palm()
    rows = []
    try:
        for group, i, z, x, noise in scenarios(pairs, seed):
            for mode in modes:
                record = mode == "adaptive" and i < 2
                row, data = engine.run(
                    net, z, x, noise, mode, estimate=mode == "adaptive", retain=record
                )
                row.update(group=group, pair=i, z=z, mode=mode, seed=noise)
                if mode == "adaptive":
                    key = row["lift_digest"]
                else:
                    assert row["lift_digest"] == key
                rows.append(row)
                if record:
                    np.savez_compressed(
                        dst / f"{group}_{i}_{int(np.sign(z[1])):+d}.npz", **data
                    )
            if i % 20 == 0 and z[1] > 0:
                print(group, i, flush=True)
    finally:
        engine.close()
    st = stats(rows)
    (dst / "result.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "pairs_per_group": pairs,
                "epoch": int(net["epoch"]),
                "stats": st,
                "records": rows,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    for key, v in st.items():
        print(
            key,
            v["retrieved"],
            v["cases"],
            "angle",
            round(v["median_axis_degrees"], 2),
            v.get("100_Hz", ""),
            flush=True,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", type=int, default=80)
    ap.add_argument("--seed", type=int, default=913223)
    ap.add_argument("--dev")
    ap.add_argument(
        "--rotate",
        action="store_true",
        help="Evaluate the faster airborne rotation policy",
    )
    ap.add_argument(
        "--high", action="store_true", help="Evaluate the frozen high-rotation policy"
    )
    ap.add_argument(
        "--home", action="store_true", help="Evaluate the return-to-position policy"
    )
    ap.add_argument(
        "--probe",
        action="store_true",
        help="Evaluate the intermediate excitation policy",
    )
    ap.add_argument("--out", type=type(OUT), default=OUT)
    ap.add_argument("--fast", action="store_true")
    opt = ap.parse_args()
    if sum([bool(opt.dev), opt.high, opt.home, opt.probe, opt.rotate]) > 1:
        ap.error("Choose just one policy")
    key = (
        "_rotate"
        if opt.rotate
        else "_high"
        if opt.high
        else "_home"
        if opt.home
        else "_probe"
        if opt.probe
        else ""
    )
    path = (
        WORK / (opt.dev + ".npz")
        if opt.dev
        else ROOT / "models" / ("pen_toss" + key + ".npz")
    )
    if (key or opt.dev) and opt.out == OUT:
        opt.out = OUT.with_name(OUT.name + (key or "_dev"))
    modes = ["adaptive"] if opt.fast else ["adaptive", "passive", "blind_return"]
    bench(dict(np.load(path)), opt.pairs, opt.seed, opt.out, modes)
