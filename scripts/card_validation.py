"""Known inputs, independent failure modes and tests of the video and force readers.

All generated records are labelled synthetic. Test files for adverse cases
live in temporary folders, separate from both simulation and hardware logs.
"""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from card_data import HERE, G, Invalid, save, write
from card_gauge import analyze, run
from card_tracking import COLORS, LENGTHS, extract
from PIL import Image, ImageDraw

S = 0.424
K = 0.297
RATE = 4.0


def sample(method, seed, *, direction=1.0, channels=("joint", "tactile"), load=0.85):
    rng = np.random.default_rng(seed)
    cfg = {
        "method": method,
        "origin": "synthetic",
        "interface": "card_card",
        "speed_mm_s": RATE,
        "material_id": "generated",
        "condition_id": "example",
        "specimen_id": str(seed),
        "camera_lag_ms": 7.0,
        "temperature_c": 22.0,
        "humidity_pct": 49.0,
        "face_pair": "front_back",
        "direction": "long",
        "pass": 1,
    }
    ts = np.arange(217) / 80.0
    shift = float(rng.uniform(-0.03, 0.03))
    onset = 1.05 + shift

    def travel(t):
        return np.minimum(np.maximum(t - onset, 0.0), 1.36) * RATE

    def jitter():
        return rng.normal(0.0, 0.012, len(ts))

    s = travel(ts)
    fields = {
        "time_s": ts + 0.007,
        "a_mm": 7 + s + jitter(),
        "b_mm": -2 + jitter(),
        "valid": np.ones(len(ts)),
    }
    logs = {"vision": fields}
    if method == "incline":
        deg = np.rad2deg(np.arctan(S))
        # Tilt from the measured initial angle at a steady 1 degree/second.
        cfg["initial_angle_deg"] = deg - (onset - 0.34)
        fields["angle_deg"] = (
            cfg["initial_angle_deg"]
            + np.maximum(ts - 0.34, 0.0)
            + rng.normal(0.0, 0.011, len(ts))
        )
        return cfg, logs
    if method == "pinch":
        fields.update(pad_a_mm=4 + s + jitter(), pad_b_mm=2 + jitter())
        cfg.update(
            sources=list(channels),
            gravity_t_m_s2=direction * G,
            gravity_n_m_s2=0.0,
            mass_a_g=1.16,
            mass_b_g=1.11,
        )
    else:
        channels = ("pull",)
        cfg.update(sled_g=load * 1e3 / G, tare_n=0.035, pull_up_deg=2.0)
    for k in channels:
        freq = {"pull": 400, "tactile": 180, "joint": 500}[k]
        t = np.arange(-0.12, 2.85, 1.0 / freq)
        lag = {"pull": 0.003, "tactile": 0.020, "joint": 0.004}[k]
        cfg[k + "_lag_ms"] = lag * 1000

        def noise(t=t):
            return rng.normal(0.0, 0.0025, len(t))

        ms = np.clip((t - (onset - 0.60)) / 0.6, 0.0, 1.0)
        ratio = np.where(
            t < onset, S * ms, K * np.clip((onset + 1.52 - t) / 0.14, 0.0, 1.0)
        )
        record = {"time_s": t + lag, "saturated": np.zeros(len(t))}
        if k == "pull":
            a = np.radians(cfg["pull_up_deg"])
            # Analytical equilibrium of a lifted tow line.
            record.update(
                pull_n=ratio * load / (np.cos(a) + ratio * np.sin(a))
                + noise()
                + cfg["tare_n"]
            )
        else:
            normal = load * (1.0 + 0.026 * np.sin(8.0 * t))
            shear = normal * ratio
            record.update(
                a_normal_n=normal + noise(),
                b_normal_n=normal + noise(),
                a_tangent_n=shear - cfg["mass_a_g"] * 1e-3 * direction * G + noise(),
                b_tangent_n=-shear - cfg["mass_b_g"] * 1e-3 * direction * G + noise(),
            )
        logs[k] = record
    return cfg, logs


def install(folder, cfg, rows):
    save(folder / "config.json", cfg)
    for name, fields in rows.items():
        write(folder / (name + ".csv"), fields)


def synthetic_frames(cover=False, wrong=False, tilt=False):
    """Rasterised external tabs. Each dot moves in sub-pixel increments."""
    scale = 5
    for i in range(56):
        img = Image.new("RGB", (540 * scale, 340 * scale), "#253647")
        draw = ImageDraw.Draw(img)
        alpha = np.deg2rad(i / 55.0 * 12.0 if tilt else 0.0)
        axis = np.array([np.cos(alpha), np.sin(alpha)])
        v = np.r_[-axis[1], axis[0]]
        for key, dy in zip(COLORS, [-22.0, -5.0, 6.0, -14.0, 16.0], strict=True):
            center = np.r_[270.0, 170.0] + v * (dy * 5)
            travel = max(0.0, i - 15.0) * 0.09 if key in ("a", "pad_a") else 0.0
            if tilt:
                travel = 0.0
            if wrong and key == "a":
                travel = 0.0
            origin = center + travel * axis * 5
            for side in (-1, 1):
                if cover and key == "b" and i == 28 and side == -1:
                    continue
                p = origin + axis * side * LENGTHS[key] * 2.5
                draw.ellipse(tuple(np.r_[p - 8, p + 8] * scale), fill=COLORS[key])
        rgb = np.array(img.resize((540, 340), Image.Resampling.BILINEAR))
        yield i / 60.0, rgb


def camera_checks():
    cfg = {"method": "pinch"}
    z = extract(synthetic_frames(), cfg)
    assert abs(z["a_mm"][-1] - z["a_mm"][0] - 3.60) < 0.055
    tt = extract(synthetic_frames(tilt=True), {"method": "incline"})
    assert (
        np.ptp(tt["a_mm"] - tt["b_mm"]) < 0.12
        and abs(tt["angle_deg"][-1] - 12.0) < 0.08
    )
    try:
        extract(synthetic_frames(cover=True), cfg)
    except Invalid as err:
        assert "0.4667s, b" in str(err)
    else:
        raise AssertionError("Failed to catch occluded marker")
    return {
        "planned_mm": 3.6,
        "camera_mm": float(z["a_mm"][-1] - z["a_mm"][0]),
        "tilt_deg": float(tt["angle_deg"][-1]),
        "missing_dot_rejected": True,
    }


def failures(folder):
    reports = {}
    for name in (
        "one_pad_slips",
        "both_cards_move_together",
        "dropped_frame",
        "reversed_force",
        "joint_gain",
        "contact_lost",
        "torque_saturated",
        "uncompensated_lag",
        "nonfinite",
        "timestamp",
        "load_jump",
        "bad_camera",
    ):
        cfg, logs = sample("pinch", 3)
        v = logs["vision"]
        f = logs["joint"]
        if name == "one_pad_slips":
            v["pad_a_mm"][-60:] += 1.2
        if name == "both_cards_move_together":
            v["b_mm"] += v["a_mm"] - 7.0
        if name == "dropped_frame":
            v["valid"][54] = 0
        if name == "reversed_force":
            f["b_tangent_n"] *= -1.0
        if name == "joint_gain":
            for key in ("a_tangent_n", "b_tangent_n"):
                f[key] *= 1.6
        if name == "contact_lost":
            f["a_normal_n"][559] = 0.0
        if name == "torque_saturated":
            f["saturated"][414] = 1.0
        if name == "uncompensated_lag":
            cfg["joint_lag_ms"] += 95.0
        if name == "nonfinite":
            v["a_mm"][99] = np.nan
        if name == "timestamp":
            f["time_s"][250] = f["time_s"][249]
        if name == "load_jump":
            for key in ("tactile", "joint"):
                for contact in ("a_normal_n", "b_normal_n"):
                    logs[key][contact][logs[key]["time_s"] > 1.25] *= 1.52
        if name == "bad_camera":
            v["a_mm"][:20] += np.linspace(0, 1.0, 20)
        install(folder, cfg, logs)
        try:
            analyze(folder)
        except Invalid as err:
            reports[name] = str(err)
        else:
            raise AssertionError(name)
    cfg, logs = sample("incline", 80)
    logs["vision"]["a_mm"][:] = 0.1
    install(folder, cfg, logs)
    bound = analyze(folder)[0]
    assert bound["status"] == "lower_bound" and "mu_static" not in bound
    return reports


def validate(check=False):
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        errors = {}
        for method, channels in [
            ("incline", ()),
            ("sled", ()),
            ("pinch", ("joint",)),
            ("pinch", ("tactile",)),
            ("pinch", ("joint", "tactile")),
        ]:
            readings = []
            for seed in range(12):
                cfg, rows = sample(
                    method,
                    seed,
                    direction=(-1) ** seed,
                    channels=channels,
                    load=[0.5, 0.85, 1.2][seed % 3],
                )
                install(temp, cfg, rows)
                r, _ = analyze(temp)
                assert abs(r["mu_static"] - S) < 0.027
                if method != "incline":
                    assert (
                        r["separate_peak_resolved"] and abs(r["mu_kinetic"] - K) < 0.009
                    )
                readings.append([r["mu_static"], r.get("mu_kinetic")])
            k = "_".join((method, *channels))
            errors[k] = {
                "count": len(readings),
                "max_abs_static_error": float(max(abs(x[0] - S) for x in readings)),
            }
            if method != "incline":
                errors[k]["max_abs_kinetic_error"] = float(
                    max(abs(x[1] - K) for x in readings)
                )
            if len(channels) != 1 and not check:
                folder = HERE / ("synthetic_" + method)
                install(folder, cfg, rows)
                run(folder)
        report = {
            "origin": "synthetic",
            "target_mu_static": S,
            "target_mu_kinetic": K,
            "series": errors,
            "refusals": failures(temp),
            "colour_tracking": camera_checks(),
        }
        if check:
            assert report == json.loads((HERE / "validation.json").read_text())
        else:
            save(HERE / "validation.json", report)
        print(
            "Friction validation",
            errors,
            "rejected",
            len(report["refusals"]),
            "invalid trials",
        )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    validate(**vars(p.parse_args()))
