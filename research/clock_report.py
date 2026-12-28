"""Audit this host's CPU scheduling evidence independently with only NumPy.

No traffic to the hand, camera, or simulator. Counters describe a frozen
input stream, including wake-up lateness and previous-cycle backlog.
"""

import argparse
import csv
import json

import numpy as np
from clock_load import ORDER, ROOT, digest

TIMING = ROOT / "reports/timing"
MODES = ("serial", "parallel")
NS = 1_000_000


def read(path):
    return json.loads(path.read_text())


def usage(stats, cpu):
    key = "cpu" + str(cpu)
    v = np.asarray(stats["after"][key]) - np.asarray(stats["before"][key])
    assert len(v) == 8 and v.sum() > 0
    return 100 * float(1 - (v[3] + v[4]) / v.sum())


def inspect(c, f):
    assert c.shape == (34400, 2) and f.shape == (860, 2)
    assert np.all(c[:, 1] >= c[:, 0]) and np.all(c[:, 0] >= 0)
    assert np.all(f[:, 1] >= f[:, 0]) and np.all(f[:, 1] <= c[::40, 1])
    late = c[:, 1] > NS
    wake = c[:, 0] > NS
    # A camera completion can only be the first observed point over the
    # deadline when this same tick began before the deadline had elapsed.
    image = (c[::40, 0] <= NS) & (f[:, 1] > NS)
    runs = []
    for trace in late.reshape(10, 3440):
        cuts = np.flatnonzero(np.diff(np.r_[False, trace, False].astype(int)))
        runs.extend(cuts[1::2] - cuts[::2])
    return {
        "ticks": len(late),
        "images": len(image),
        "p50_us": float(np.median(c[:, 1]) / 1000),
        "p99_us": float(np.quantile(c[:, 1], 0.99) / 1000),
        "maximum_us": float(c[:, 1].max() / 1000),
        "over_1ms": int(late.sum()),
        "over_3ms": int((c[:, 1] > 3 * NS).sum()),
        "longest_run": int(max(runs, default=0)),
        "late_at_start": int(wake.sum()),
        "late_at_image": int(image.sum()),
        "late_in_remainder": int(late.sum() - wake.sum() - image.sum()),
        "over_1ms_at_rgb": int(late[::40].sum()),
        "camera_after_slot": int((f[:, 1] > 0).sum()),
        "camera_after_wake": int((f[:, 1] > c[::40, 0]).sum()),
    }


def audit(folder):
    run = read(folder / "run.json")
    phase = run["block"]
    assert phase in ("concurrent", "lighter") and phase == folder.name
    assert (
        run["manifest"]
        == read(ROOT / "reports/pen/response_edge.json")["manifest_sha256"]
    )
    assert tuple(run["increments"]) == (ORDER if phase == "concurrent" else ORDER[::-1])
    rows = []
    for i, offset in enumerate(run["increments"]):
        item = folder / str(i)
        spec = read(item / "clock.json")
        usage_log = read(item / "cpu.json")
        path = item / "clock.npz"
        assert digest(path) == spec["traces_sha256"]
        nice = min(19, run["initial_nice"] + offset)
        assert spec["manifest_sha256"] == run["manifest"] and spec["nice"] == nice
        assert spec["cpus"] == run["cpus"] and spec["logical_cores"] == run["cores"]
        assert (spec["raw_after_ms"], spec["accepted_after_ms"], spec["spin_us"]) == (
            15,
            20,
            120,
        )
        assert len(spec["camera_processes"]) == 10
        for j, task in enumerate([spec["control_process"], *spec["camera_processes"]]):
            assert task["nice"] == nice and task["affinity"] == [
                run["cpus"][int(j != 0)]
            ]
            assert task["scheduler"] == 0
        assert (
            len(spec["rows"]) == 20 and max(v["max_abs"] for v in spec["rows"]) <= 1e-10
        )
        with np.load(path, allow_pickle=False) as z:
            assert len(z.files) == 40
            for mode in MODES:
                c, f = [
                    np.concatenate([z[f"{mode}_{n}_{suffix}"] for n in range(10)])
                    for suffix in ("control", "camera")
                ]
                data = inspect(c, f)
                assert np.all(f[:, 0] >= (0 if mode == "serial" else -5 * NS))
                record = spec[mode]
                for k, name in (
                    ("over_1ms", "all_missed"),
                    ("over_1ms_at_rgb", "rgb_missed"),
                    ("p99_us", "ready_p99_us"),
                    ("maximum_us", "ready_max_us"),
                    ("camera_after_slot", "image_done_after_target"),
                ):
                    np.testing.assert_allclose(
                        data[k], record[name], rtol=1e-12, atol=1e-7
                    )
                rows.append(
                    dict(
                        block=phase,
                        repeat=i,
                        mode=mode,
                        nice=nice,
                        started=spec["start"]["time_utc"],
                        load_begin=spec["start"]["load_1_5_15"][0],
                        load_end=spec["end"]["load_1_5_15"][0],
                        host_busy_pct=usage(usage_log, ""),
                        control_cpu_busy_pct=usage(usage_log, spec["cpus"][0]),
                        camera_cpu_busy_pct=usage(usage_log, spec["cpus"][1]),
                        **data,
                    )
                )
    return rows


def main(args):
    base = TIMING
    rows = []
    for name in args.blocks:
        batch = audit(base / name)
        rows.extend(batch)
        for n in sorted({v["nice"] for v in batch}):
            for mode in MODES:
                group = [v for v in batch if v["mode"] == mode and v["nice"] == n]
                print(
                    name,
                    n,
                    mode,
                    len(group),
                    "runs",
                    *[
                        f"{k}={np.median([v[k] for v in group]):.2f}"
                        for k in (
                            "host_busy_pct",
                            "over_1ms",
                            "over_1ms_at_rgb",
                            "late_at_start",
                            "p99_us",
                            "maximum_us",
                        )
                    ],
                )
    target = base / "measurements.csv"
    if args.write:
        with target.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    else:
        with target.open() as f:
            saved = list(csv.DictReader(f))
        saved = [r for r in saved if r["block"] in args.blocks]
        for before, after in zip(saved, rows, strict=True):
            assert before.keys() == after.keys()
            for k, v in after.items():
                if isinstance(v, float):
                    assert np.isclose(float(before[k]), v, rtol=1e-12, atol=1e-7)
                else:
                    assert before[k] == str(v)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--blocks",
        nargs="+",
        default=["concurrent", "lighter"],
        choices=["concurrent", "lighter"],
    )
    p.add_argument(
        "--write", action="store_true", help="Regenerate the compact source table"
    )
    if not __debug__:
        raise RuntimeError("Enable assertions to check timer records")
    main(p.parse_args())
