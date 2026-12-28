"""Two successive fingertip transfers of a single coin in one T800 integration."""

import argparse
from contextlib import nullcontext

import numpy as np
from dual_pass import BALANCED_EMPTY_MM, Deferred, aperture, aperture_ok, consistent
from dual_trial import NQ, SIDES, Amendment, archive, local, model, simulate
from dual_vision import Pair, extrinsics
from magic_model import OUT
from pass_refine import refit
from pass_stereo import fit
from roundtrip_plan import END, aim, plan
from wrist_drop import offscreen
from wrist_profile import DIAMETER
from wrist_review import pair

NAME = "roundtrip"
# Each gate is a new pair of exposures. The first image cannot authorize a move.
SCHEDULE = (
    ("start", (80, 150), ("right",)),
    ("close_left", (1080, 1160), SIDES),
    ("release_right", (1760, 1840), SIDES),
    ("separate_left", (2180, 2260), ("left",)),
    ("show_left", (3930, 4190), ("left",)),
    ("center_right", (6080, 6160), SIDES),
    ("release_left", (6800, 6840), SIDES),
    ("separate_right", (7180, 7260), ("right",)),
    ("show_right", (8500, 8820), ("right",)),
)
EXTRAS = (
    0,
    520,
    1520,
    2010,
    2540,
    2940,
    3460,
    4520,
    5120,
    5660,
    6400,
    6680,
    7010,
    7620,
    8120,
    8980,
)
EMPTY_RIGHT_MM = 27.47


def evaluate(m, r, observations, *, at=int):
    q = r["qpos"]
    n = round(0.001 / m.opt.timestep)
    w = r["loads"]
    grip = w[:, :, 1:3].min(2)
    shared = grip.min(1) > 0.03
    overlap = []
    for lo, hi in [(1500, 2300), (6500, 7300)]:
        lo, hi = at(lo), at(hi)
        edges = np.diff(np.r_[0, shared[lo * n : hi * n].astype(int), 0])
        a, b = np.where(edges == 1)[0], np.where(edges == -1)[0]
        start = end = 0.0
        if len(a):
            i = (b - a).argmax()
            start, end = lo + float(a[i]) / n, lo + float(b[i]) / n
        overlap.append([start, end])
    miss = int(np.sum(grip[120 * n :].max(1) <= 0.01))
    separate = []
    for side, a, b in ((0, 120, 1650), (1, 2220, 6600), (0, 7220, END)):
        a, b = at(a), at(b)
        z = grip[a * n : b * n]
        separate.append(
            [float(z[:, side].min()), float(w[a * n : b * n, 1 - side].max())]
        )
    coin = q[:, NQ : NQ + 3] * 1e3
    reach = float(np.linalg.norm(coin[at(4600) * n] - coin[0]))
    drift = float(np.linalg.norm(coin[-1] - coin[0]))
    errors = [local(q, r["palm"][:, j])[:, :3] * 1000.0 for j in (0, 1)]
    settled = [
        float(
            np.linalg.norm(
                errors[j][(t - 300) * n : t * n] - errors[j][t * n], axis=1
            ).max()
        )
        for j, t in [(1, at(4600)), (0, at(END))]
    ]
    stereo_error = [
        float(np.linalg.norm(np.array(v["fit"]["center_world_mm"]) - coin[v["ms"] * n]))
        for v in observations
        if "fit" in v
    ]
    outside = [
        offscreen(m, q, range(at(a), at(b) + 1))
        for a, b in [(1130, 3450), (5900, 8030)]
    ]
    other = float(w[:, :, [0, 3, 4, 5]].max())
    ok = bool(
        all(b - a > 100.0 for a, b in overlap)
        and miss == 0
        and other < 1.0e-6
        and all(a > 0.05 and b == 0.0 for a, b in separate)
        and w.max() < 3.0
        and not r["other_contacts"]
        and r["overlap_m"].max() * 1e3 < 0.08
        and reach > 80.0
        and drift < 1.5
        and max(settled) < 0.2
        and max(stereo_error) < 1.0
        and all(s["checked_ms"] == s["outside_both"] for s in outside)
    )
    return {
        "passed": ok,
        "shared_windows_ms": overlap,
        "shared_ms": [b - a for a, b in overlap],
        "unsupported_steps": miss,
        "min_pair_and_max_opposite_n": separate,
        "peak_digit_n": float(w.max()),
        "other_digits_or_palm_n": other,
        "outward_mm": reach,
        "return_error_mm": drift,
        "last_300ms_drift_in_hand_mm": settled,
        "stereo_error_mm": stereo_error,
        "head_audit": outside,
        "observations": observations,
    }


def perform(
    *,
    saved=None,
    inspect=True,
    correction=True,
    finish="stay",
    angle=9.0,
    preload=0.38,
    arm_bias=None,
    return_bias=None,
    override=None,
    recovery=None,
    **config,
):
    if finish not in ("stay", "unwind", "optical"):
        raise ValueError("Unknown return finishing strategy")
    m = model(**config)
    d, p, u = plan(
        m, angle=angle, preload=preload, arm_bias=arm_bias, return_bias=return_bias
    )
    n = round(0.001 / m.opt.timestep)
    camera = Pair(lambda: model(True, **config), saved=saved)
    stamps = {t: (name, ab, sides) for name, ab, sides in SCHEDULE for t in ab}
    records = {}
    rgb = {}
    allow = []
    # Default to holding the last approved reference at each decision.
    start = np.repeat(u[:1], len(u), axis=0)
    first = u.copy()
    first[4600 * n :] = u[4600 * n]
    grasp = first.copy()
    grasp[:, :22] = start[:, :22]
    second = u.copy()
    second[4600 * n :, 22:] = first[4600 * n :, 22:]

    aimed = p

    def gate(q, t, now=None):
        nonlocal aimed
        now = t if now is None else now
        name, (a, b), sides = stamps[t]
        if name == "separate_right" and finish == "optical":
            sides = SIDES
        enc = q[:NQ]
        row = {"ms": now, "gate": name}
        images = {}
        for side in sides:
            frame = camera.read(q, side, now)
            if override is not None:
                frame = override(side, now, frame)
            images[side] = rgb[side, t] = frame
            row[side] = refit(frame, side)
        receiver = "left" if t < 5000 else "right"
        if len(sides) == 2:
            row["comparison"] = consistent(m, enc, row)
            row["fit"] = fit(m, enc, images, row)
        if t >= 1760:
            row["span_mm"] = aperture(m, enc, receiver)
        records[t] = row
        if t != b:
            return
        valid = all(
            not np.array_equal(rgb[k, a], rgb[k, b])
            and pair(records[a][k], records[b][k], "pinch")
            for k in sides
        )
        if len(sides) == 2:
            valid &= all(records[j]["fit"]["accepted"] for j in (a, b))
            if valid:
                valid &= (
                    np.linalg.norm(
                        np.subtract(
                            records[a]["fit"]["center_world_mm"],
                            records[b]["fit"]["center_world_mm"],
                        )
                    )
                    < 0.65
                )
            # Prior to moving the open right hand, triangulate the outlines
            # together. Both actual releases retain all independent tests.
            if name != "center_right":
                valid &= all(records[j]["comparison"]["accepted"] for j in (a, b))
        if name.startswith("release"):
            empty = BALANCED_EMPTY_MM if receiver == "left" else EMPTY_RIGHT_MM
            row["span_confirmed"] = aperture_ok(
                records[a]["span_mm"], records[b]["span_mm"], empty
            )
            valid &= row["span_confirmed"]
        if name.startswith(("separate", "show")):
            valid &= all(abs(records[j]["span_mm"] - DIAMETER) < 0.25 for j in (a, b))
        if not valid:
            raise Deferred(name, list(records.values()))
        allow.append(name)
        if name == "close_left":
            return (1240 - b) * n, grasp[1240 * n :]
        if name == "release_right":
            return (1890 - b) * n, first[1890 * n :]
        if name == "center_right":
            offset = np.mean(
                [records[j]["fit"]["slot_error_mm"]["right"] for j in (a, b)], axis=0
            )
            if not correction:
                offset[:] = 0.0
            aimed, delta = aim(m, p, enc, offset, unwind=finish == "unwind")
            row["optical_offset_mm"] = offset.tolist()
            row["ik_adjustment_rad"] = delta.tolist()
            return Amendment(60 * n, second[6220 * n :], aimed)
        if name == "release_left":
            return (6890 - b) * n, u[6890 * n :]
        if name == "separate_right" and finish == "optical":
            # Both wrists still see the disk immediately after the left hand
            # opens. Compare two absolute stereo fixes, then aim the closed
            # right hand after its partner retracts. No object truth.
            def mean_position(times):
                return np.mean(
                    [records[j]["fit"]["center_world_mm"] for j in times], axis=0
                )

            shift = mean_position((1080, 1160)) - mean_position((a, b))
            origin = extrinsics(m, enc)[0][1]
            if np.linalg.norm(shift) > 1.5:
                raise Deferred(name, list(records.values()))
            updated, delta = aim(m, aimed, enc, origin.T @ shift, final=True)
            row["return_mm"] = shift.tolist()
            row["ik_adjustment_rad"] = delta.tolist()
            return Amendment(60 * n, u[(b + 60) * n :], updated)

    try:
        if recovery is not None:
            if saved is not None or inspect:
                raise ValueError(
                    "Live recovery requires fresh camera exposures and inspect=False"
                )
            r = recovery.run(m, d, p, start, stamps, gate)
            report = (
                {"passed": False}
                if recovery.latched
                else evaluate(m, r, list(records.values()), at=recovery.at)
            )
            report["approved"] = allow
            return m, r, report, camera.images
        r = simulate(
            m, d, p, start, guard={t * n: lambda q, t=t: gate(q, t) for t in stamps}
        )
        np.testing.assert_array_equal(r["ctrl"][:, :44], u)
        if inspect:
            for t in sorted((*stamps, *EXTRAS)):
                for side in SIDES:
                    if (side, t) not in rgb:
                        camera.read(r["qpos"][t * n], side, t)
    finally:
        camera.close()
    report = evaluate(m, r, list(records.values()))
    report["approved"] = allow
    return m, r, report, camera.images


def record(check=False):
    with np.load(OUT / (NAME + ".npz")) if check else nullcontext() as src:
        _, r, report, images = perform(saved=src)
    print({k: v for k, v in report.items() if k != "observations"}, flush=True)
    archive(NAME, model(True), r, report, images, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    try:
        record(**vars(p.parse_args()))
    except Deferred as exc:
        print(exc.step, exc.trace[-2:])
        raise
