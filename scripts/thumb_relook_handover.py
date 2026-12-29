"""Paired thought experiment about the state a recovered hand passes to a flick.

Only the offline simulation copy receives a pen velocity increment. The replayed
commands, earlier contact evidence, onset and original completion test stay fixed.
"""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
from thumb_pause import PHOTO
from thumb_pause_data import write_csv
from thumb_relook_actions import BANK, apply
from thumb_relook_audit import rows
from thumb_relook_data import jobs, pool
from thumb_relook_fast import Fork
from thumb_relook_grasp import H, check, regrip
from thumb_relook_return import UNIVERSAL
from thumb_relook_rust import SCALE, integers

OFFSETS = (0, -1, 1, -5, 5)


def starts(folder):
    for split in ("confirm", "confirm_fine"):
        live = [r for r in rows(folder, split + "_rust.csv") if r["policy"] == "local"]
        for c, r in zip(jobs(split), live, strict=True):
            assert (c[0], c[3]) == (int(r["seed"]), int(r["sub"]))
            if r["regrip"] == "1":
                # Selection uses the actually chosen action, never the final success.
                assert r["status"] == "launched" and r["again"] == r["restored"] == "1"
                yield c, r


def controls(c, action):
    delay = c[4]
    u = apply(regrip(delay, UNIVERSAL), BANK[action], PHOTO + delay + H)
    return integers(u) / SCALE


def compare(job, offsets=OFFSETS):
    c, original = job
    seed, group, noise, sub, delay, _ = c
    launch = int(original["launch"])
    action = int(original["action"])
    u = controls(c, action)
    assert len(u) == launch + 1040
    f = Fork(c, u, launch)
    m = f.m
    barrel = m.geom_bodyid[f.pen]
    j = m.body_jntadr[barrel]
    assert m.jnt_type[j] == mj.mjtJoint.mjJNT_FREE and m.jnt_dofadr[j] == 22
    v0 = f.d.qvel[23]
    prefix = f.s[: launch * sub].copy()
    facts = []
    for delta in offsets:
        f.d.qvel[23] = v0 + delta / 1000
        r, t, sides = f.evaluate(u, True, 0, True)
        check(r, t, sides, f.sensor, PHOTO + delay, sub)
        for key in ("restored", "again", "clamped"):
            assert r[key] == int(original[key])
        if offsets == OFFSETS:
            assert r["ready"] == r["restored"] == r["again"] == r["clamped"] == 1
        np.testing.assert_array_equal(f.s[: launch * sub], prefix)
        np.testing.assert_array_equal(t["q"][launch * sub], f.d.qpos)
        if delta == 0:
            for k in (
                "ok",
                "turn",
                "solo",
                "stable",
                "safe",
                "dist_mm",
                "degrees",
                "depth_mm",
                "coast_deg",
            ):
                assert float(original[k]) == r[k], (c, k, original[k], r[k])
        facts.append(
            {
                "seed": seed,
                "sub": sub,
                "group": group,
                "noise": noise,
                "launch": launch,
                "action": action,
                "vy_mm_s": v0 * 1000,
                "delta_mm_s": delta,
                **{
                    k: r[k]
                    for k in (
                        "dist_mm",
                        "tilt_deg",
                        "error_mrad",
                        "restored",
                        "ready",
                        "turn",
                        "solo",
                        "stable",
                        "safe",
                        "degrees",
                        "coast_deg",
                        "ok",
                    )
                },
            }
        )
    return facts


def analyze(folder):
    data = rows(folder, "handover.csv")
    grouped = {k: [] for k in (1, 2, 4)}
    for (c, ref), i in zip(
        starts(folder), range(0, len(data), len(OFFSETS)), strict=True
    ):
        group = data[i : i + len(OFFSETS)]
        assert [int(r["delta_mm_s"]) for r in group] == list(OFFSETS)
        assert group[0]["ok"] == ref["ok"]
        for r in group:
            assert (int(r["seed"]), int(r["sub"])) == (c[0], c[3])
            assert r["ready"] == r["restored"] == "1"
            assert all(
                r[k] == group[0][k]
                for k in (
                    "dist_mm",
                    "tilt_deg",
                    "error_mrad",
                    "action",
                    "launch",
                    "vy_mm_s",
                )
            )
        grouped[c[3]].append(group)
    for sub, groups in grouped.items():
        for k in (1, 5):
            selected = [i for i, v in enumerate(OFFSETS) if abs(v) <= k]

            def results(field, selected=selected, groups=groups):
                return np.array([[int(g[i][field]) for i in selected] for g in groups])

            x = results("ok")
            good = x[:, 0] == 1
            stable = x.min(1) == 1
            lost = good & ~stable
            varying = x.min(1) != x.max(1)
            yield {
                "sub": sub,
                "n": len(groups),
                "range_mm_s": k,
                "nominal": int(good.sum()),
                "all_pass": int(stable.sum()),
                "lost": int(lost.sum()),
                "changed": int(varying.sum()),
                "gained": int((~good & varying).sum()),
                **{
                    field + "_changed": int((np.ptp(results(field), axis=1) > 0).sum())
                    for field in ("turn", "solo", "stable", "safe")
                },
            }


def remaining(job, *, observe=None):
    """Try every still feasible index correction under three velocity hypotheses."""
    c, original = job
    seed, _, _, sub, delay, _ = c
    a = int(original["action"])
    launch = int(original["launch"])
    u = controls(c, a)
    f = Fork(c, u, launch)
    nominal = f.d.qvel[23]
    signals = observe(f, launch) if observe is not None else None
    options = [integers(apply(u, v, PHOTO + delay + H)) / SCALE for v in BANK[1:8]]
    # The chosen thumb motion, if any, is already in the shared prefix.
    selected = a - 1 if 1 <= a <= 7 else 3
    np.testing.assert_array_equal(options[selected], u)
    scores = []
    for delta in OFFSETS[:3]:
        f.d.qvel[23] = nominal + delta / 1000
        bits = []
        for z in options:
            r, t, s = f.evaluate(z, True, 0, True)
            check(r, t, s, f.sensor, PHOTO + delay, sub)
            assert r["restored"] == r["ready"] == r["again"] == 1
            bits.append(str(r["ok"]))
        scores.append("".join(bits))
    summary = {
        "seed": seed,
        "sub": sub,
        "selected": selected,
        "nominal": scores[0],
        "minus": scores[1],
        "plus": scores[2],
    }
    return summary if observe is None else (summary, signals)


def feasible(folder):
    baseline = rows(folder, "handover.csv")
    scans = rows(folder, "options.csv")
    groups = {k: [] for k in ("1", "2", "4")}
    for i, r in zip(range(0, len(baseline), len(OFFSETS)), scans, strict=True):
        col = int(r["selected"])
        bits = []
        for key, b in zip(
            ("nominal", "minus", "plus"), baseline[i : i + 3], strict=True
        ):
            assert (r["seed"], r["sub"], r[key][col]) == (b["seed"], b["sub"], b["ok"])
            assert len(r[key]) == 7 and set(r[key]) <= {"0", "1"}
            bits.append(list(map(int, r[key])))
        groups[r["sub"]].append(bits)
    for sub, choices in groups.items():
        x = np.array(choices, dtype=bool)
        common = x.all(1)
        separate = x.any(2).all(1)
        yield {
            "sub": sub,
            "n": len(x),
            "best_single_shift": int(x[:, 0].sum(0).max()),
            "per_case_nominal": int(x[:, 0].any(1).sum()),
            "none_nominal": int((~x[:, 0].any(1)).sum()),
            "one_action_for_three": int(common.any(1).sum()),
            "separate_actions_only": int((separate & ~common.any(1)).sum()),
            "at_least_one_unreachable": int((~separate).sum()),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--run", action="store_true")
    p.add_argument("--options", action="store_true")
    a = p.parse_args()
    if a.run:
        with pool(a.jobs) as workers:
            groups = workers.map(compare, starts(a.folder), buffersize=8)
            write_csv(a.folder / "handover.csv", [r for group in groups for r in group])
    write_csv(a.folder / "handover_summary.csv", list(analyze(a.folder)))
    if a.options:
        with pool(a.jobs) as workers:
            data = list(workers.map(remaining, starts(a.folder), buffersize=8))
            write_csv(a.folder / "options.csv", data)
    if (a.folder / "options.csv").exists():
        write_csv(a.folder / "options_summary.csv", list(feasible(a.folder)))
