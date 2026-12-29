"""Fresh comparison of when to spend one additional camera exposure after regripping.

Only the simulator changes the velocity. Each live policy starts before contact,
receives the original noise and uses the Weftlark output at every tick.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from thumb_pause_data import write_csv
from thumb_relook_audit import difference, rows
from thumb_relook_catch import FIELDS, SHIFTS
from thumb_relook_catch_fit import archive, choose, policy, preferences
from thumb_relook_data import jobs, pool
from thumb_relook_handover import OFFSETS
from thumb_relook_rust import execute


def cases():
    return jobs("fresh") + jobs("fresh_fine")


def runs(folder):
    for c, r in zip(cases(), rows(folder, "fresh_rust.csv"), strict=True):
        assert (c[0], c[3], c[4], c[5]) == tuple(
            int(r[k]) for k in ("seed", "sub", "delay", "eta")
        )
        assert r["policy"] == "local" and r["stamp"] == r["used"] == "0"
        assert int(r["hold"]) == int(c[-1] > 89)
        assert (r["outcome"] == "unknown") == (r["status"] != "launched")
        assert (r["outcome"] == "success") == (r["ok"] == "1")
        yield c, r


def selected(folder):
    for c, r in runs(folder):
        if r["regrip"] == "1":
            # Neither success nor the otherwise unobservable pose selects the case.
            if r["status"] != "launched":
                raise ValueError("regrip veto must remain in the denominator")
            yield c, r


def experiment(job):
    folder, c, delta = job
    if delta is None:
        return execute((folder, c, "local"))
    r, _, s = execute((folder, c, "intercept"), True, velocity_change=delta)
    a = s.intercept
    assert r["regrip"] and a.x is not None and not s.asked
    x = a.frame if a.used else [""] * 4
    r.update(
        delta=delta,
        stamp=235 if a.asked else 0,
        used=int(a.used),
        tactile=SHIFTS[a.prior],
        shift=SHIFTS[a.index],
        **dict(
            zip(("extra_x", "extra_y", "extra_angle", "extra_width"), x, strict=True)
        ),
    )
    return r


def collect(folder, n, live):
    if live:
        work = [(folder, c, v) for c, _ in selected(folder) for v in OFFSETS[:3]]
    else:
        work = [(folder, c, None) for c in cases()]
    path = folder / ("fresh_intercept.csv" if live else "fresh_rust.csv")
    done = rows(folder, path.name) if path.exists() else []
    for k, r in enumerate(done):
        _, c, delta = work[k]
        assert (int(r["seed"]), int(r["sub"])) == (c[0], c[3])
        if live:
            assert int(r["delta"]) == delta
    with pool(n) as workers, path.open("a") as f:
        w = None
        for i, r in enumerate(
            workers.map(experiment, work[len(done) :], buffersize=n * 3)
        ):
            if w is None:
                w = csv.DictWriter(f, fieldnames=list(r), lineterminator="\n")
                if not f.tell():
                    w.writeheader()
            w.writerow(r)
            f.flush()
            if i % 100 == 0:
                print(path.stem, i + len(done), len(work), flush=True)


def actions(d, model):
    n = len(d["seed"])
    x, rgb = (d[k].reshape(3 * n, -1) for k in ("x", "rgb"))
    touch, look = preferences(model, x)
    good = np.isfinite(rgb).all(1)
    seen = touch.copy()
    if good.any():
        seen[good] = choose(model, touch[good], rgb[good])
    none = np.zeros(3 * n, dtype=bool)
    return {
        "original": (np.zeros_like(touch), none, none),
        "fixed": (np.full_like(touch, model["fixed"]), none, none),
        "touch": (touch, none, none),
        "always": (seen, ~none, good),
        "intercept": (np.where(look, seen, touch), look, look & good),
    }


def summarize(folder):
    data = archive(folder, "fresh")
    model = policy(folder)
    n = len(data["seed"])
    choices = actions(data, model)
    marked = {
        m: data["y"]
        .reshape(n * 3, len(SHIFTS), -1)[np.arange(n * 3), a]
        .reshape(n, 3, -1)
        for m, (a, _, _) in choices.items()
    }
    live = rows(folder, "fresh_intercept.csv")
    starts = list(selected(folder))
    assert len(live) == n * 3 and len(starts) == n
    act, asked, used = choices["intercept"]
    for i, r in enumerate(live):
        j, k = divmod(i, 3)
        c, b = starts[j]
        assert (
            (int(r["seed"]), int(r["sub"]))
            == (c[0], c[3])
            == (data["seed"][j], data["sub"][j])
        )
        assert r["policy"] == "intercept" and int(r["delta"]) == OFFSETS[k]
        for name in (
            "hold",
            "delay",
            "eta",
            "risk",
            "first",
            "action",
            "status",
            "launch",
            "writes",
        ):
            assert r[name] == b[name]
        assert r["status"] == "launched" and int(r["writes"]) == int(r["launch"]) + 1040
        assert int(r["stamp"]) == (235 if asked[i] else 0) and int(r["used"]) == int(
            used[i]
        )
        assert int(r["shift"]) == SHIFTS[act[i]]
        assert int(r["tactile"]) == SHIFTS[choices["touch"][0][i]]
        for h, field in enumerate(FIELDS):
            if field != "ready":
                assert int(r[field]) == marked["intercept"][j, k, h], (i, field)
        if used[i]:
            v = [float(r["extra_" + name]) for name in ("x", "y", "angle", "width")]
            np.testing.assert_array_equal(data["rgb"][j, k], v)
        if k == 0:
            assert marked["original"][j, k, 0] == int(b["ok"])
    for sub in (1, 2, 4):
        group = [r for c, r in runs(folder) if c[3] == sub]
        remainder = [r for r in group if r["regrip"] == "0"]
        g = data["sub"] == sub
        assert len(remainder) + g.sum() == len(group)
        for m, (index, look, useful) in choices.items():
            q = marked[m][g]
            z = q[:, :, 0]
            stats = {
                "sub": sub,
                "policy": m,
                "n": len(z),
                "ok": int(z[:, 0].sum()),
                "three": int(z.min(1).sum()),
                "minus": int(z[:, 1].sum()),
                "plus": int(z[:, 2].sum()),
                "shots": int(look.reshape(n, 3)[g, 0].sum()),
                "used": int(useful.reshape(n, 3)[g, 0].sum()),
                "changes": int((index.reshape(n, 3)[g, 0] != 0).sum()),
                "changes_from_touch": int(
                    ((index != choices["touch"][0]).reshape(n, 3)[g, 0]).sum()
                ),
                "possible_nominal": int(data["y"][g, 0, :, 0].max(axis=1).sum()),
                "reacted": int((np.ptp(index.reshape(n, 3)[g], axis=1) != 0).sum()),
                "violations": int((q[:, 0, 1] == 0).sum()),
                "all_n": len(group),
                "all_ok": int(z[:, 0].sum()) + sum(int(r["ok"]) for r in remainder),
                "first": sum(int(r["first"]) for r in group),
                "unknown": sum(r["outcome"] == "unknown" for r in group),
            }
            for base in ("original", "touch", "always"):
                other = marked[base][g, :, 0]
                for k, x, y in (
                    ("", z[:, 0], other[:, 0]),
                    ("_three", z.min(1), other.min(1)),
                ):
                    name = base + k
                    stats[name + "_gain"], stats[name + "_loss"], stats[name + "_p"] = (
                        difference(x, y)
                    )
            yield stats


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--baseline", action="store_true")
    p.add_argument("--live", action="store_true")
    a = p.parse_args()
    if a.baseline:
        collect(a.folder, a.jobs, False)
        print("regrips", len(list(selected(a.folder))))
    if a.live:
        collect(a.folder, a.jobs, True)
    if not a.baseline and not a.live:
        write_csv(a.folder / "fresh.csv", list(summarize(a.folder)))
