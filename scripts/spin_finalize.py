"""Package the best long-horizon controller and silence changes on unused channels."""

import argparse
from pathlib import Path

import numpy as np
from spin import CACHE, GROUPS
from spin_run import config


def build(folder, output, rule=0):
    net = dict(np.load(folder / "net.npz"))
    tune = np.load(folder / "switch.npz")
    net["rule"] = tune["rules"][rule]
    g = int(net["g"])
    net["steerfallback"] = 13 if g == 2 else 7
    if (folder / "entry.npz").exists():
        net["entry"] = np.load(folder / "entry.npz")["entry"][0].copy()
    # The same closing actuator sequence is used by the sensor-free and visual evaluations.
    net["common_brake"] = True
    for sl in GROUPS:
        if np.all(
            np.ptp(
                net["steer"][:, :, sl].reshape(-1, net["steer"][:, :, sl].shape[-1]),
                axis=0,
            )
            < 1.0e-9
        ):
            for key in ["entry", "brake"]:
                net[key][..., sl] = net["pre"][-1, sl]
    np.savez_compressed(output, **net)
    return net


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--g", type=int, choices=[0, 2], required=True)
    p.add_argument("--rule", type=int, default=0)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    build(CACHE / f"control{a.g}", a.out or config(a.g), a.rule)
