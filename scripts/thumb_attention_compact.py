"""Build the C99 candidate provider and compare its decisions and targets bit for bit."""

import ctypes as ct
import subprocess
import sys
from pathlib import Path

import numpy as np
from thumb_attention import POLICY, decide, rules
from thumb_attention_data import commands
from thumb_attention_stats import read

ROOT = POLICY.parents[1]


def build(out):
    out.mkdir(parents=True, exist_ok=True)
    (axis, width, lo, hi) = rules()[0]["guard"]
    assert (axis, width) == (4, 40)
    l, r = rules()[0]["band"]
    at, values, offset = [], [], [0]
    for a, start, end in [(1, 0, 360), (0, 360, 1150), (1, 360, 1150), (3, 360, 1150)]:
        u = commands(a)
        assert np.array_equal(u[:360], commands(1)[:360])
        mask = np.diff(u, axis=0, prepend=np.zeros_like(u[:1])) != 0
        mask[0] = True
        t, j = np.nonzero(mask[start:end])
        t += start
        at.extend(t * 22 + j)
        values.extend(u[t, j])
        offset.append(len(at))
    assert max(at) < 65536 and max(offset) < 65536
    with (out / "thumb_table.h").open("w") as f:
        print(
            f"enum {{ OUTER_MIN={lo}, OUTER_MAX={hi}, INNER_MIN={l}, INNER_MAX={r} }};",
            file=f,
        )
        for typ, name, x in [
            ("uint16_t", "at", at),
            ("int32_t", "value", values),
            ("uint16_t", "offset", offset),
        ]:
            print(f"static const {typ} {name}[] = {{", file=f)
            for i in range(0, len(x), 12):
                print(",".join(map(str, x[i : i + 12])) + ",", file=f)
            print("};", file=f)
    so = out / "compact.so"
    subprocess.run(
        [
            "cc",
            "-std=c99",
            "-O2",
            "-Werror",
            "-Wall",
            "-Wextra",
            "-shared",
            "-fPIC",
            "-I",
            str(out),
            str(ROOT / "deploy/thumb_gate/compact.c"),
            "-o",
            str(so),
        ],
        check=True,
    )
    return ct.CDLL(str(so.resolve()))


def verify(lib, folder):
    lib.spin_size.restype = lib.table_size.restype = ct.c_size_t
    print(
        "bytes: state, tables, dense",
        lib.spin_size(),
        lib.table_size(),
        3 * commands(1).nbytes,
    )
    for band, name in enumerate(("guard", "band")):
        for row in read(folder / "samples.csv"):
            x = [int(row[f"normal_{i}"]) for i in range(25)]
            expected = decide(name, x)
            assert lib.spin_decide(sum(x[9::5]), band) == (
                2 if expected == "C" else expected
            )
    for row in read(folder / "pairs.csv"):
        if row["policy"] == "band":
            assert lib.spin_decide(int(row["sum_ip"]), 1) == (
                2 if int(row["frames"]) else int(row["action"])
            )
    dest = (ct.c_int32 * 22)()
    for band, q, visual, a in [
        (0, 495300, 0, 0),
        (0, 495300, 1, 1),
        (0, 495300, 3, 3),
        (1, 495300, -1, 3),
        (1, 495000, -1, 1),
    ]:
        state = ct.create_string_buffer(lib.spin_size())
        result = np.empty_like(commands(a))
        for t in range(1150):
            request = lib.spin_tick(state, t, q, band, visual if t == 360 else -1, dest)
            assert request == int(t == 350 and visual != -1)
            result[t] = dest
        np.testing.assert_array_equal(result, commands(a))
        assert lib.spin_tick(state, 1150, q, band, -1, dest) == -1


if __name__ == "__main__":
    verify(build(Path(sys.argv[1])), ROOT / "reports/pen/thumb_attention")
