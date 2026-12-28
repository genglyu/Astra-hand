"""Build paired inertial overlays and tabulated laws for fixed-clamp gloves."""

import argparse
import json
from xml.etree import ElementTree as ET

import numpy as np
import mujoco as mj
from hand import wave_xml
from glove_bow import ROOT, MIDDLE, THUMB, TIP, BASAL, BASE, bank
from glove_elastic import AA, FE
from glove_model import mass_distribution, rotor, overlay, write_json, install

VARIANTS = ("three", "thumb", "base", "thumb_base")


def fixed_law(index, system, *, side=True, leaves=True, trim=(0.0, 0.0, 0.0, 0.0)):
    if system not in VARIANTS or index not in ("free", "center", "full"):
        raise ValueError((index, system))
    if len(trim) != 4 or max(abs(np.asarray(trim))) > 2.0:
        raise ValueError(trim)
    q = np.deg2rad(np.arange(-320, 1031) * 0.1)
    records = []

    def add(j, pack, damp):
        x = bank(pack)
        axis = x["angles"]
        y = x["torque"].copy()
        if pack is BASAL:
            y -= np.interp(0.0, axis, y)  # exactly circular at mid position
        t = np.interp(q, axis, y)
        e = np.interp(q, axis, x["energy"])
        # No frictional credit from an imaginary sliding sleeve.
        records.append((int(j), t, e, np.zeros_like(q), damp))

    for k, j in enumerate(AA):
        if side and (k or index != "free"):
            t, e = rotor(q, np.deg2rad(trim[k]))
            records.append((int(j), t, e, np.full_like(q, 0.002), 0.006))
        if leaves and (k or index == "full"):
            add(FE[k], ROOT, 0.008)
            add(FE[k] + 2, MIDDLE, 0.002)
    if leaves and system in ("thumb", "thumb_base"):
        add(2, THUMB, 0.006)
        add(4, TIP, 0.002)
    if side and system in ("base", "thumb_base"):
        add(1, BASAL, 0.009)
    joints, t, e, dry, v = zip(*sorted(records, key=lambda x: x[0]), strict=True)
    return dict(
        index=index,
        system=system,
        trim_deg=list(trim),
        joints=list(joints),
        q0=float(q[0]),
        dq=float(q[1] - q[0]),
        Nm=np.stack(t),
        J=np.stack(e),
        drag=np.stack(dry),
        Ns=list(v),
    )


def export(index, system, left=False):
    from glove_fixed import Frame

    d = Frame(index=index, system=system, left=left)
    path = BASE / "model" / f"{d.side}_{index}_{system}"
    profile = fixed_law(index, system)
    weights = mass_distribution(d)
    weights.update(
        system=system, approx="neutral clamp-to-clamp strips split at midspan"
    )
    write_json(path.with_suffix(".json"), weights)
    np.savez_compressed(path.with_suffix(".npz"), **profile)
    overlay(left, weights, profile, path.with_suffix(".urdf"))
    m = mj.MjModel.from_xml_string(
        ET.tostring(install(wave_xml(left=left), weights), encoding="unicode")
    )
    np.testing.assert_allclose(
        m.body_mass.sum() - d.m.body_mass.sum(), weights["grams"] * 0.001, atol=1.0e-8
    )
    assert m.nq == 22 and m.nu == 22
    print(
        path.name,
        round(weights["grams"], 2),
        len(weights["parts"]),
        len(profile["joints"]),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--left", action="store_true")
    p.add_argument("--system", nargs="+", default=VARIANTS, choices=VARIANTS)
    p.add_argument("--index", nargs="+", default=["free", "center", "full"])
    args = p.parse_args()
    for system in args.system:
        for index in args.index:
            export(index, system, args.left)
