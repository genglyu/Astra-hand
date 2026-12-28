"""Standalone CPU playback. No dynamics, training packages or balance labels required."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from palm_runtime import replay as throws
from pen_again import replay as restart
from pen_balance import early
from pen_condition import replay as respond
from pen_policy import read_camera
from pen_runtime import replay as spin
from toss_hold import replay as land
from toss_policy import from_image
from toss_response import SCHEMES, estimate


def rotate(net, probe, early_rgb, early_enc, rgb, enc, prior=None):
    if prior is None:
        prior = early(probe, np.stack([read_camera(a) for a in early_rgb]), early_enc)
    cmd, memory, _ = spin(net, rgb, enc, prior)
    return np.vstack([np.tile(probe["probe"], (40, 1)), cmd]), memory


def continuous(net, pre_rgb, pre_e, rgb, encoders):
    """One probe, three rounds. No manual reset, success flag or property hints."""
    stream = [np.tile(net["probe"], (40, 1))]
    memory = None
    for images, q in zip(rgb, encoders, strict=True):
        cmd, _, memory = respond(net, images, q, pre_rgb, pre_e, memory)
        stream.append(cmd)
    return np.vstack(stream), memory


def balances(net, rgb, encoders):
    """Diagnostics at the first release. Never feed outputs to the catch policy."""
    p = np.stack([from_image(img) for img in rgb])
    return {
        k: estimate(net, k, p[:npix], encoders[:nq])
        for k, (npix, nq) in SCHEMES.items()
    }


def check(folder):
    def load(name):
        with np.load(folder / (name + ".npz"), allow_pickle=False) as f:
            return dict(f)

    models = load("spin"), load("balance")
    reference = load("reference")
    s = load("turn_inputs")
    assert set(s) == {"rgb", "encoders", "early_rgb", "early_encoders", "new_pen"}
    t = load("throw_inputs")
    assert set(t) == {"rgb", "encoders"}
    previous = None
    spin_err = []
    estimates = []
    for i, new in enumerate(s["new_pen"]):
        if new:
            previous = None
        cmd, previous = rotate(
            *models,
            s["early_rgb"][i],
            s["early_encoders"][i],
            s["rgb"][i],
            s["encoders"][i],
            previous,
        )
        spin_err.append(float(abs(reference["turn"][i] - cmd).max()))
        estimates.append(round(previous, 4))
    throwing = load("catch")
    toss_err = []
    for i, (rgb, encoders) in enumerate(zip(t["rgb"], t["encoders"], strict=True)):
        cmd, _ = throws(throwing, rgb, encoders)
        toss_err.append(float(abs(reference["catch"][i] - cmd).max()))
    resume = load("restart")
    m = load("restart_inputs")
    assert set(m) == {
        "rgb",
        "encoders",
        "early_rgb",
        "early_encoders",
        "extra_rgb",
        "extra_q",
    }
    restart_err = []
    for i, early_rgb in enumerate(m["early_rgb"]):
        prefix, memory = rotate(
            *models, early_rgb, m["early_encoders"][i], m["rgb"][i], m["encoders"][i]
        )
        stream = [prefix]
        for images, q in zip(m["extra_rgb"][i], m["extra_q"][i], strict=True):
            p = np.stack([read_camera(a) for a in images])
            stream.append(restart(models[0], resume, p, q, memory))
        restart_err.append(
            float(abs(reference["restart"][i] - np.vstack(stream)).max())
        )
    landing = load("landing")
    d = load("landing_inputs")
    assert set(d) == {"rgb", "encoders"}
    land_err = []
    for i, (images, angles) in enumerate(zip(d["rgb"], d["encoders"], strict=True)):
        cmd = land(landing, images, angles)
        land_err.append(float(abs(reference["landing"][i] - cmd).max()))
    chain = load("chain")
    coast = load("readout")
    a = load("chain_inputs")
    assert set(a) == {"rgb", "encoders"}
    chain_err = []
    first_throw = []
    for i, (images, angles) in enumerate(zip(a["rgb"], a["encoders"], strict=True)):
        # Compare the commands after the measured actuator time delay.
        cmd = land(chain, images, angles, delay=True)
        chain_err.append(float(abs(reference["chain"][i] - cmd).max()))
        first_throw.append(balances(coast, images[0], angles[0]))
    active = load("complete")
    x = load("complete_inputs")
    assert set(x) == {"pre_rgb", "pre_e", "rgb", "e"}
    full_err = []
    desc = []
    for i, pre_rgb in enumerate(x["pre_rgb"]):
        cmd, y = continuous(active, pre_rgb, x["pre_e"][i], x["rgb"][i], x["e"][i])
        full_err.append(float(abs(reference["complete"][i] - cmd).max()))
        desc.append(y.tolist())
    hist = spin_err + toss_err + restart_err + land_err + chain_err + full_err
    if not np.isfinite(hist).all() or max(hist) > 1e-7:
        raise RuntimeError("Unmatched actuator commands")
    return {
        "turn_replays": len(spin_err),
        "estimated_offset_mm": estimates,
        "catch_series": len(toss_err),
        "restart_series": len(restart_err),
        "landing_series": len(land_err),
        "chain_series": len(chain_err),
        "complete_series": len(full_err),
        "complete_estimates_g_mm_mu_mm": desc,
        "first_throw_estimates_mm": first_throw,
        "throws_per_series": len(t["rgb"][0]),
        "max_abs_rad": max(hist),
        "numpy_only": not any(m in sys.modules for m in ("torch", "mujoco", "scipy")),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path(__file__).resolve().parent)
    print(json.dumps(check(p.parse_args().folder), indent=2))
