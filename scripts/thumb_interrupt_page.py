"""Offline time-line of one held start, all decision times and the prediction study."""

import argparse
import csv
import json
import tempfile
from pathlib import Path

import numpy as np
from thumb_defer_evidence import plain, table
from thumb_defer_sim import data
from thumb_defer_source import DEST
from thumb_interrupt import DUE, LAGS, Return, cohort
from thumb_relook_rust import SCALE, integers
from thumb_room_census import SUBSTEPS

TRACE = "interrupt_trace.csv"
PAGE = "interrupt.html"
TEMPLATE = Path(__file__).with_suffix(".html")


def rows(folder, name):
    with (folder / name).open() as f:
        return list(csv.DictReader(f))


def simulate(item, b=None, i=None):
    """Load values are minima over an interval. Pads are the arriving 1 kHz reading."""
    c, first = item
    s = Return(c, first)
    r, sub = s.r, s.sub
    for k in LAGS:
        s.lag = k
        s.release(DUE)
        pads = s.f.sensor.pad[r - 24 : r + DUE + 1, 1:].min(1)
        drop = np.flatnonzero(pads <= 0.020) - 24
        stop = max(int(drop[0]), k) if len(drop) else DUE
        if b is not None:
            np.testing.assert_array_equal(b["hold"][i, k], s.hold)
            np.testing.assert_array_equal(
                b["end_support"][i, k], s.supported(r - 25, r + stop)
            )
            assert stop == b["through"][i, k]
            assert (pads[: k + 25].min(), pads[k + 24]) == tuple(
                b["arrival"][i, k, [0, 4]]
            )
        cmd = integers(s.raw).astype(np.int64)
        for tick in range(stop + 1):
            t = r + tick
            side = s.f.s[(t - 1) * sub : t * sub, 62:64].min()
            offsets = np.max(np.abs(cmd[t - 1] - cmd[r - 1])) / SCALE
            yield {
                "seed": c[0],
                "sub": sub,
                "k": k,
                "ms": tick,
                "min_pad_mn": round(pads[24 + tick] * 1000),
                "min_load_mn": round(float(side) * 1000, 6),
                "last_target_delta_mrad": round(float(offsets) * 1000, 6),
            }


def build(folder, signal, out):
    work = cohort(folder)
    b = data(folder / "interrupt.npz")
    tests = rows(folder, "interrupt.csv")
    examples = rows(folder, "interrupt_examples.csv")
    skill = json.loads((signal / "notice_summary.json").read_text())
    notice = rows(signal, "notice_by_k.csv")
    source = []
    groups = {}
    for sub in SUBSTEPS:
        i = next(i for i, (c, _) in enumerate(work) if c[3] == sub)
        c = work[i][0]
        seed = c[0]
        assert b["seed"][i] == seed == work[0][0][0]
        group = list(simulate(work[i], b, i))
        source.extend(group)
        overview = [
            {k: int(v) for k, v in row.items() if k != "travel_rad"}
            for row in tests
            if int(row["sub"]) == sub
        ]
        case = [
            row
            for row in examples
            if row["example"] == "first" and int(row["sub"]) == sub
        ]
        stats = skill["sub"][str(sub)]
        compare = {}
        for key in stats["methods"]:
            a = [
                row for row in notice if int(row["sub"]) == sub and row["method"] == key
            ]
            assert [int(r["k"]) for r in a] == list(LAGS)
            compare[key] = [
                [int(r[x]) for x in ("valid", "overclaims", "missed", "offered")]
                for r in a
            ]
            assert sum(r[0] for r in compare[key]) == stats["methods"][key]["valid"]
        curves = []
        for k in LAGS:
            assert (
                int(case[k]["seed"]) == seed
                and int(case[k]["k"]) == k
                and overview[k]["k"] == k
            )
            local = [row for row in group if row["k"] == k]
            through = int(case[k]["physical_until_ms"])
            assert len(local) == through + 1
            curves.append(
                [
                    [
                        row["min_pad_mn"],
                        row["min_load_mn"],
                        row["last_target_delta_mrad"],
                    ]
                    for row in local
                ]
            )
            assert int(case[k]["retained"]) == int(
                (b["stage"][i, k] >= 2)
                and b["end_support"][i, k, 2]
                and b["history"][i]
            )
        groups[sub] = {
            "seed": seed,
            "curves": curves,
            "totals": overview,
            "example": case,
            "comparison": compare,
            "stats": stats,
        }
    table(out / TRACE, source)
    text = TEMPLATE.read_text()
    assert text.count("@@DATA@@") == 1
    raw = json.dumps(
        groups,
        ensure_ascii=False,
        allow_nan=False,
        default=plain,
        separators=(",", ":"),
    )
    (out / PAGE).write_text(text.replace("@@DATA@@", raw.replace("<", r"\u003c")))
    print(
        "checked",
        len(source),
        "intervals",
        len(groups),
        "integration steps",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, nargs="?", default=DEST)
    parser.add_argument("--signal", type=Path)
    parser.add_argument(
        "--out", type=Path, help="Directory for the HTML page and trace"
    )
    parser.add_argument("--verify", action="store_true")
    a = parser.parse_args()
    signal = a.signal or a.folder.parent / "thumb_signal"
    target = a.out or a.folder
    if a.verify:
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            build(a.folder, signal, out)
            for file in (PAGE, TRACE):
                if (out / file).read_bytes() != (target / file).read_bytes():
                    raise ValueError(f"reconstructed {file} differs")
    else:
        target.mkdir(parents=True, exist_ok=True)
        build(a.folder, signal, target)
