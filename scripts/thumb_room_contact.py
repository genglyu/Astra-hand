"""Replay already graded zero-correction strikes. Never route on these traces."""

import argparse
from pathlib import Path

import numpy as np
from thumb_pause_data import write_csv
from thumb_relook_data import pool
from thumb_room_census import SUBSTEPS, reached
from thumb_room_exchange import rotation
from thumb_room_grid import dataset, load
from thumb_room_motion import N
from thumb_room_rank import library
from thumb_room_sim import EFFECTS, Start

PROFILES = ("plain", "pose", "wide")
END = 70
MAX = END * max(SUBSTEPS)
COAST = (
    "sweep_deg",
    "support_share",
    "other_peak_n",
    "offset_peak_mm",
    "first_other_ms",
    "lz70",
    "lz180",
    "lz290",
    "first_far_ms",
    "offset70_mm",
    "delta_lz_5ms",
)


def spin(model, q, v):
    """Clockwise vertical spin momentum about the pen COM, in µN m s."""
    pen = model.body("pen")
    assert not pen.ipos.any()
    axes = rotation(pen.iquat)
    inertia = (axes * pen.inertia) @ axes.T
    vertical = rotation(q[25:])[2]
    return -1e6 * (vertical @ inertia @ v[25:])


def momentum(model, history, tick):
    # q[0] is the initial state. Both v[0] and q[1] are post-step.
    return spin(model, history["q"][tick], history["v"][tick - 1])


def coast(s, t):
    j, end = ((s.launch + ms) * s.sub for ms in (END, 290))
    load = t["load"][j:end]
    other = load[:, 1:].sum(1)
    hits = np.flatnonzero(other >= 0.005)
    gap = t["q"][j:end, 22:24] - t["pivot"][j:end, :2]
    radius = 1000 * np.linalg.norm(gap, axis=1)
    far = np.flatnonzero(radius >= 20)
    delta = np.nan
    if len(hits) and j + hits[0] + 5 * s.sub <= end:
        i = j + hits[0]
        delta = momentum(s.f.m, t, i + 5 * s.sub) - momentum(s.f.m, t, i)
    return (
        t["rotation"][end] - t["rotation"][j],
        (load[:, 0] > 0.005).mean(),
        other.max(),
        radius.max(),
        END + hits[0] / s.sub if len(hits) else -1,
        *(momentum(s.f.m, t, (s.launch + ms) * s.sub) for ms in (END, 180, 290)),
        END + far[0] / s.sub if len(far) else -1,
        radius[0],
        delta,
    )


def failures(metrics):
    return {
        "short": metrics[..., 0] <= 210,
        "low_support": metrics[..., 1] <= 0.25,
        "other_contact": metrics[..., 2] >= 0.005,
        "far": metrics[..., 3] >= 20,
    }


def trace(job):
    item, params = job
    s = Start(*item)
    i, j = s.launch * s.sub, (s.launch + END) * s.sub
    force = np.full((len(params), MAX, 2), np.nan)
    theta = np.full((len(params), END + 1), np.nan)
    offset = np.full((len(params), 3), np.nan)
    distance = np.full(len(params), np.nan)
    free = np.full((len(params), len(COAST)), np.nan)
    impact = np.full((len(params), 3), np.nan)
    effect = np.full((len(params), len(EFFECTS)), np.nan)
    effect[:, 0] = 0
    hand = []
    target = None
    for k, p in enumerate(params):
        h = s.handoff(p)
        hand.append(h)
        if not h[0]:
            continue
        r, t = s.run(N, 0, keep=True)
        if target is None:
            target = t["ctrl"][s.launch :].copy()
        np.testing.assert_array_equal(t["ctrl"][s.launch :], target)
        linear = (t["q"][i : j + 1, 22:25] - t["pivot"][i : j + 1]) * 1000
        distance[k] = np.linalg.norm(linear, axis=1).max()
        offset[k] = linear[0]
        theta[k] = t["rotation"][i : j + 1 : s.sub] - t["rotation"][i]
        force[k, : j - i] = s.f.s[i:j, 62:64]
        np.testing.assert_array_equal(force[k, : j - i].sum(1), t["load"][i:j, 1])
        free[k] = coast(s, t)
        if free[k, 4] >= 0:
            tick = i + int(free[k, 4] * s.sub)
            impact[k] = s.f.s[tick, 62:65]
            np.testing.assert_array_equal(
                [impact[k, :2].sum(), impact[k, 2]], t["load"][tick, 1:]
            )
        effect[k] = [r[key] for key in EFFECTS]
    return {
        "force": force,
        "angle": theta,
        "offset": offset,
        "distance": distance,
        "coast": free,
        "impact": impact,
        "result": effect,
        "hand": np.stack(hand),
        "seed": s.case[0],
        "sub": s.sub,
    }


def verify(data, d, sl=slice(None)):
    cols = [list(d["profiles"]).index(k) for k in PROFILES]
    for k in ("seed", "sub"):
        np.testing.assert_array_equal(data[k], d[k][sl])
    np.testing.assert_array_equal(data["profiles"], np.array(PROFILES))
    np.testing.assert_array_equal(data["coast_names"], np.array(COAST))
    np.testing.assert_array_equal(data["hand"], d["hand"][sl][:, cols])
    np.testing.assert_array_equal(data["result"], d["grid"][sl][:, cols, N, 0])
    valid = data["hand"][..., 0] == 1
    size = valid.shape
    for k, shape in (
        ("offset", (3,)),
        ("distance", ()),
        ("angle", (END + 1,)),
    ):
        assert data[k].shape == (*size, *shape)
        assert np.isfinite(data[k][valid]).all() and np.isnan(data[k][~valid]).all()
    assert (data["distance"][valid] <= 120).all()
    assert (data["angle"][..., 0][valid] == 0).all()
    assert data["coast"].shape == (*size, len(COAST))
    assert np.isnan(data["coast"][~valid]).all()
    c = data["coast"][valid]
    assert np.isfinite(c[:, :-1]).all()
    result = data["result"][valid]
    np.testing.assert_allclose(
        c[:, 0], result[:, EFFECTS.index("coast_deg")], rtol=0, atol=5.01e-7
    )
    fail = failures(c)
    np.testing.assert_array_equal(
        ~np.logical_or.reduce(list(fail.values())), result[:, EFFECTS.index("solo")]
    )
    assert ((c[:, 1] >= 0) & (c[:, 1] <= 1)).all() and (c[:, 2:4] >= 0).all()
    for key, col in (("other_contact", 4), ("far", 8)):
        assert (c[~fail[key], col] == -1).all()
        first = c[fail[key], col]
        assert ((first >= END) & (first < 290)).all()
    assert ((c[:, 9] >= 0) & (c[:, 9] <= c[:, 3])).all()
    np.testing.assert_array_equal(c[:, 9] >= 20, c[:, 8] == END)
    whole = fail["other_contact"] & (c[:, 4] <= 285)
    assert np.isfinite(c[whole, -1]).all() and np.isnan(c[~whole, -1]).all()
    assert data["impact"].shape == (*size, 3)
    struck = valid & (data["coast"][..., 4] >= 0)
    onset = data["impact"][struck]
    assert np.isnan(data["impact"][~struck]).all()
    assert np.isfinite(onset).all() and (onset >= 0).all()
    assert (onset.sum(1) >= 0.005).all()
    keep = valid[..., None] & (np.arange(MAX) < data["sub"][:, None, None] * END)
    force = data["force"]
    assert force.shape == (*size, MAX, 2)
    assert (
        np.isfinite(force[keep]).all()
        and (force[keep] >= 0).all()
        and np.isnan(force[~keep]).all()
    )
    return valid


def collect(folder, n):
    d = dataset(folder, "assessment")
    dest = folder / "contact.npz"
    if dest.exists():
        verify(load(dest), d)
        return
    pairs = reached(folder)
    params = [library(folder)[k] for k in PROFILES]
    scratch = folder / "chunks"
    scratch.mkdir(exist_ok=True)
    parts = []
    with pool(n) as workers:
        for i in range(0, len(pairs), 48):
            sl = slice(i, i + 48)
            path = scratch / f"contact_events_{i:04}.npz"
            if not path.exists():
                batch = list(workers.map(trace, [(item, params) for item in pairs[sl]]))
                data = {k: np.stack([r[k] for r in batch]) for k in batch[0]}
                data["profiles"] = np.array(PROFILES)
                data["coast_names"] = np.array(COAST)
                verify(data, d, sl)
                tmp = path.with_suffix(".writing.npz")
                np.savez_compressed(tmp, **data)
                tmp.replace(path)
            part = load(path)
            verify(part, d, sl)
            parts.append(part)
            print("contact", i + len(pairs[sl]), len(pairs), flush=True)
    full = {
        k: np.concatenate([part[k] for part in parts])
        for k in parts[0]
        if k not in ("profiles", "coast_names")
    }
    full["profiles"] = np.array(PROFILES)
    full["coast_names"] = np.array(COAST)
    verify(full, d)
    np.savez_compressed(dest, **full)


def measurements(force, angle, sub):
    """Sensor intervals are [t,t+step). Absent contacts have no onset time."""
    if force.shape[1:] != (END * sub, 2) or angle.shape != (len(force), END + 1):
        raise ValueError("unexpected time base")
    hit = force > 0.005
    onset = np.where(hit.any(1), hit.argmax(1) / sub, np.nan)
    both = np.isfinite(onset).all(1)
    data = {
        "degrees_33": angle[:, 33],
        "degrees_70": angle[:, 70],
        "speed_rad_s": np.deg2rad(angle[:, 70] - angle[:, 65]) / 0.005,
    }
    for k, tag in enumerate(("index", "middle")):
        data[tag + "_first_ms"] = onset[:, k]
        data[tag + "_duration_ms"] = hit[:, :, k].sum(1) / sub
        data[tag + "_normal_mNs"] = force[:, :, k].sum(1) / sub
    counts = {
        "both": int(both.sum()),
        "middle_first": int((onset[:, 1] < onset[:, 0]).sum()),
        "index_first": int((onset[:, 0] < onset[:, 1]).sum()),
        "same_interval": int((onset[:, 0] == onset[:, 1]).sum()),
    }
    assert (
        counts["both"]
        == counts["middle_first"] + counts["index_first"] + counts["same_interval"]
    )
    return data, counts


def summarize(folder, out):
    d = dataset(folder, "assessment")
    data = load(folder / "contact.npz")
    valid = verify(data, d)
    rows = []
    for sub in SUBSTEPS:
        ids = d["sub"] == sub
        sl = ids & valid.all(1)
        for i, p in enumerate(PROFILES):
            f = data["force"][sl, i, : sub * END]
            angle = data["angle"][sl, i]
            raw, counts = measurements(f, angle, sub)
            c = data["coast"][sl, i]
            for key, v in zip(COAST, c.T, strict=True):
                raw[key] = (
                    np.where(v < 0, np.nan, v)
                    if key in ("first_other_ms", "first_far_ms")
                    else v
                )
            for key, mask in failures(c).items():
                counts[key] = int(mask.sum())
            counts["solo"] = int(data["result"][sl, i, EFFECTS.index("solo")].sum())
            struck, far = c[:, 4] >= 0, c[:, 8] >= 0
            counts["both_violations"] = int((struck & far).sum())
            counts["far_first"] = int((struck & far & (c[:, 8] < c[:, 4])).sum())
            counts["tied"] = int((struck & far & (c[:, 8] == c[:, 4])).sum())
            onset = data["impact"][sl, i][struck]
            for k, tag in enumerate(("index", "middle", "rest")):
                counts["onset_" + tag] = int((onset[:, k] > 0).sum())
            counts["full_5ms"] = int(np.isfinite(c[:, -1]).sum())
            counts["spin_lost"] = int((c[:, -1] < 0).sum())
            plain = data["coast"][sl, PROFILES.index("plain")]
            counts["reversal_vs_plain"] = int(
                (
                    (c[:, 5] > plain[:, 5])
                    & (c[:, 7] < plain[:, 7])
                    & (c[:, 0] < plain[:, 0])
                ).sum()
            )
            for k, axis in enumerate("xyz"):
                raw[axis + "_mm"] = data["offset"][sl, i, k]
            row = {
                "sub": sub,
                "program": p,
                "reached": int(ids.sum()),
                "matched": int(sl.sum()),
                "ok": int(data["result"][sl, i, 0].sum()),
                **counts,
            }
            for key, v in raw.items():
                row[key] = (
                    round(float(np.nanmedian(v)), 6) if np.isfinite(v).any() else ""
                )
            rows.append(row)
    write_csv(out / "contact.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--run", action="store_true")
    a = parser.parse_args()
    if a.run:
        collect(a.folder, a.jobs)
    summarize(a.folder, a.folder)
