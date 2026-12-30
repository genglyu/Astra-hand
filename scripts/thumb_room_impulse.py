"""Attribute contact impulses on the originally replayed pen, never a new action."""

import argparse
from copy import copy
from pathlib import Path

import mujoco as mj
import numpy as np
from thumb_pause_data import write_csv
from thumb_relook_data import pool
from thumb_room_census import SUBSTEPS, reached
from thumb_room_contact import COAST, PROFILES, spin
from thumb_room_grid import load
from thumb_room_motion import N
from thumb_room_rank import library
from thumb_room_sim import Start

GROUPS = ("thumb", "index", "middle", "rest")
FIELDS = (*GROUPS, "constraint", "passive", "change", "residual")


def torques(f, d):
    """World z for the pen about its own COM, positive counterclockwise here."""
    m = f.m
    body = m.geom_bodyid[f.pen]
    load = np.zeros(4)
    moment = np.zeros(4)
    wrench = np.empty(6)
    for i, c in enumerate(d.contact):
        if c.efc_address < 0 or f.pen not in c.geom:
            continue
        mj.mj_contactForce(m, d, i, wrench)
        # Contact force on geom[1] is positive along the contact normal.
        side = int(c.geom[1] == f.pen)
        group = f.groups[m.geom_bodyid[c.geom[1 - side]]]
        group = {-1: 3, 0: 0, 1: 1, 2: 2, 3: 0}[group]
        load[group] += wrench[0]
        axes = c.frame.reshape(3, 3).T
        force = axes @ wrench[:3]
        arm = c.pos - d.xipos[body]
        tau = arm[0] * force[1] - arm[1] * force[0] + axes[2] @ wrench[3:]
        moment[group] += tau if side else -tau
    vertical = d.xmat[body].reshape(3, 3)[2]
    constraint = vertical @ d.qfrc_constraint[25:]
    passive = vertical @ d.qfrc_passive[25:]
    if abs(moment.sum() - constraint) > 1e-10:
        raise ValueError("contact torque differs from pen constraint torque")
    return load, np.r_[moment, constraint, passive]


def window(s, onset, first, target):
    """Replay only through the end of an already scored 5 ms window."""
    f = s.f
    sub, m, d, cmd = s.sub, f.m, copy(f.d), s.options[N]
    i = (s.launch + first) * sub
    if not 70 <= first <= 285 or i != int(i) or not s.transition[0]:
        raise ValueError("no complete permitted window")
    start = int(i)
    f.run(d, cmd, s.launch, start // sub)
    total = np.zeros(6)
    for tick in range((start // sub) * sub, start + 5 * sub):
        if tick % sub == 0:
            t = tick // sub
            f.sensor(t, m, d)
            m.opt.wind[:] = f.flow[int(t >= 220)]
            d.ctrl[:] = cmd[t]
        if tick == start:
            before = spin(m, d.qpos, d.qvel)
        mj.mj_step(m, d)
        if tick < start:
            continue
        # Contacts, xmat and xipos refer to the start of this interval.
        load, tau = torques(f, d)
        if tick == start:
            np.testing.assert_array_equal(load[1:], onset)
        total -= tau * (1e6 * m.opt.timestep)
    change = spin(m, d.qpos, d.qvel) - before
    np.testing.assert_allclose(change, target, rtol=0, atol=1e-8)
    return np.r_[total, change, change - total[4] - total[5]]


def trace(job):
    item, params, hand, events, loads = job
    s = Start(*item)
    out = np.full((len(PROFILES), len(FIELDS)), np.nan)
    for k, p in enumerate(params):
        first, delta = events[
            k, [COAST.index("first_other_ms"), COAST.index("delta_lz_5ms")]
        ]
        if not np.isfinite(delta):
            continue
        np.testing.assert_array_equal(s.handoff(p), hand[k])
        out[k] = window(s, loads[k], first, delta)
    return out


def verify(data, c):
    for k in ("profiles", "seed", "sub"):
        np.testing.assert_array_equal(data[k], c[k])
    np.testing.assert_array_equal(data["profiles"], PROFILES)
    np.testing.assert_array_equal(data["fields"], FIELDS)
    np.testing.assert_array_equal(c["coast_names"], COAST)
    delta = c["coast"][..., COAST.index("delta_lz_5ms")]
    valid = np.isfinite(delta)
    assert data["impulse"].shape == (*valid.shape, len(FIELDS))
    assert np.isnan(data["impulse"][~valid]).all()
    a = data["impulse"][valid]
    assert np.isfinite(a).all()
    np.testing.assert_allclose(a[:, 6], delta[valid], atol=1e-8, rtol=0)
    np.testing.assert_allclose(a[:, :4].sum(1), a[:, 4], atol=1e-6, rtol=0)
    np.testing.assert_allclose(a[:, 6] - a[:, 4] - a[:, 5], a[:, 7], atol=1e-10, rtol=0)
    return valid


def collect(folder, n):
    c = load(folder / "contact.npz")
    dest = folder / "impulse.npz"
    if dest.exists():
        verify(load(dest), c)
        return
    pairs = reached(folder)
    np.testing.assert_array_equal(
        [(item[0], item[3]) for item, _ in pairs], np.c_[c["seed"], c["sub"]]
    )
    params = [library(folder)[k] for k in PROFILES]
    jobs = [
        (item, params, c["hand"][i], c["coast"][i], c["impact"][i])
        for i, item in enumerate(pairs)
    ]
    with pool(n) as workers:
        results = []
        for i, result in enumerate(workers.map(trace, jobs), 1):
            results.append(result)
            if i % 100 == 0 or i == len(pairs):
                print("impulse", i, len(pairs), flush=True)
    data = {
        "impulse": np.stack(results),
        "fields": np.array(FIELDS),
        "profiles": c["profiles"],
        "sub": c["sub"],
        "seed": c["seed"],
    }
    verify(data, c)
    tmp = dest.with_suffix(".writing.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(dest)


def summarize(folder, out):
    data = load(folder / "impulse.npz")
    valid = verify(data, load(folder / "contact.npz"))
    rows = []
    for sub in SUBSTEPS:
        for k, profile in enumerate(PROFILES):
            mask = (data["sub"] == sub) & valid[:, k]
            a = data["impulse"][mask, k]
            nonthumb = a[:, 1:4].sum(1)
            row = {
                "sub": sub,
                "program": profile,
                "full_5ms": len(a),
                "nonthumb_braking": int((nonthumb < 0).sum()),
                "spin_lost": int((a[:, 6] < 0).sum()),
                "nonthumb": round(float(np.median(nonthumb)), 6),
                "p95_abs_residual": round(float(np.percentile(abs(a[:, 7]), 95)), 6),
            }
            for j, tag in enumerate(GROUPS):
                row[tag + "_braking"] = int((a[:, j] < 0).sum())
            for j, tag in enumerate(FIELDS):
                row[tag] = round(float(np.median(a[:, j])), 6)
            rows.append(row)
    write_csv(out / "impulse.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--run", action="store_true")
    a = p.parse_args()
    if a.run:
        collect(a.folder, a.jobs)
    summarize(a.folder, a.folder)
