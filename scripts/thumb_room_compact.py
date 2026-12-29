"""Compile the practiced 12-input selector to four short walks and an exact table.

No policy training or threshold tuning here. In particular, retain the argmax
of the sum of leaf vectors, not a majority vote among trees.
"""

import argparse
import itertools
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from relook_policy import infer
from thumb_room_grid import STAGES, dataset
from thumb_room_motion import SHIFTS
from thumb_room_policy import compact, frozen

HERE = Path(__file__).resolve().parents[1] / "deploy/thumb_room"
# Conditional on the split columns of the actual practiced model. Any new
# dependency must block this earlier interface and be reviewed, never imputed.
AT_REPLY = (1, 2, 3, 7, 8, 9)
NEG = np.float32(-np.inf)
POS = np.float32(np.inf)


def floor32(value):
    """Largest float32 <= the original double threshold, preserving every split."""
    a = np.float32(value)
    if not np.isfinite(a):
        raise ValueError("finite, in-range split required")
    cut = np.nextafter(a, NEG) if float(a) > value else a
    assert float(cut) <= value < float(np.nextafter(cut, POS))
    return cut


def encode(forest):
    assert forest["width"] == 12 and len(forest["forest"]) == 4
    nodes, cuts, roots, leaves = [], [], [], []
    for tree in forest["forest"]:

        def visit(i, lo, hi, depth=0, tree=tree):
            node = tree[i]
            col = node[0]
            if col == -1:
                assert len(node) == 36 and depth <= 3
                leaves[-1].append((lo, hi, np.array(node[1:])))
                return 127 + len(leaves[-1])
            assert 0 <= col < 12 and depth < 3
            k = len(nodes)
            cut = floor32(node[1])
            nodes.append(None)
            cuts.append(cut)
            low, high = lo.copy(), hi.copy()
            high[col] = min(high[col], cut)
            low[col] = max(low[col], np.nextafter(cut, POS))
            left = visit(i + 1, lo, high, depth + 1, tree)
            right = visit(node[2], low, hi, depth + 1, tree)
            nodes[k] = [col, left, right]
            return k

        leaves.append([])
        bound = np.full(12, np.finfo(np.float32).max, dtype=np.float32)
        roots.append(visit(0, -bound, bound))
    return nodes, cuts, roots, leaves


def enumerate_leaves(leaves):
    shape = tuple(map(len, leaves))
    output = np.empty(shape, np.uint8)
    feasible = np.zeros(shape, bool)
    samples, targets = [], []
    for key in np.ndindex(shape):
        group = [a[i] for a, i in zip(leaves, key, strict=True)]
        lo, hi, scores = zip(*group, strict=True)
        # Keep the order of floating-point additions and the first maximum.
        score = scores[0].copy()
        for other in scores[1:]:
            score += other
        output[key] = int((score / 4).argmax())
        lower, upper = np.max(lo, axis=0), np.min(hi, axis=0)
        if (lower <= upper).all():
            feasible[key] = True
            samples.append(np.clip(np.zeros(12, np.float32), lower, upper))
            targets.append(output[key])
    return output, feasible, np.stack(samples), np.array(targets)


def reduce_rows(output):
    """Merge identical suffixes. Reorder the lookup, never the score additions."""
    best = None
    for order in itertools.permutations(range(4)):
        cur = output.transpose(order)
        tables = []
        for stride in reversed(cur.shape):
            unique, cur = np.unique(
                cur.reshape(-1, stride), axis=0, return_inverse=True
            )
            tables.insert(0, unique)
        assert len(tables[0]) == 1
        size = sum(a.size for a in tables)
        width = 1 if max(a.max() for a in tables) < 256 else 2
        if best is None or size * width < best[0]:
            best = (size * width, width, order, tables)
    count, width, order, tables = best
    for key in np.ndindex(output.shape):
        row = 0
        for i, table in zip(order, tables, strict=True):
            row = table[row, key[i]]
        assert row == output[key]
    return count, width, order, tables


def combine(rows, first):
    """Encode the remaining function for each prefix. -1 denotes a cell which
    cannot be reached by any finite input. Codes 0..34 are terminal actions.
    """
    table = []
    parents = np.full(len(rows), -1)
    for i in np.argsort(-(rows >= 0).sum(1), kind="stable"):
        row = rows[i]
        known = row[row >= 0]
        if not len(known):
            continue
        if not first and known[0] < 35 and (known == known[0]).all():
            parents[i] = known[0]
            continue
        for k, prev in enumerate(table):
            if all(a < 0 or b < 0 or a == b for a, b in zip(row, prev, strict=True)):
                prev[prev < 0] = row[prev < 0]
                parents[i] = 35 + k
                break
        else:
            parents[i] = 35 + len(table)
            table.append(row.copy())
    return parents, np.array(table, int).reshape(-1, rows.shape[1])


def reachable_tables(output, feasible):
    """Try all tree orders and verify every feasible tuple after row merging."""
    best = None
    for order in itertools.permutations(range(4)):
        cur = np.where(feasible, output.astype(int), -1).transpose(order)
        tables = []
        for i, width in reversed(list(enumerate(cur.shape))):
            cur, table = combine(cur.reshape(-1, width), i == 0)
            tables.insert(0, table)
        assert cur.tolist() == [35]
        size = sum(a.size for a in tables)
        unit = 1 if max(a.max(initial=0) for a in tables) < 255 else 2
        if best is None or size * unit < best[0]:
            best = size * unit, unit, order, tables
    count, unit, order, tables = best
    for key in zip(*np.nonzero(feasible), strict=True):
        value = 35
        for i, table in zip(order, tables, strict=True):
            value = table[value - 35, key[i]]
            if value < 35:
                break
        assert value == output[key]
    return count, unit, order, tables


def integer_microradians(values):
    a = np.asarray(values)
    b = np.rint(a * 1000).astype(np.int32)
    np.testing.assert_array_equal(b / 1000.0, a)
    return b


def generate(m):
    nodes, cuts, roots, leaves = encode(m["compact"])
    columns = sorted({n[0] for n in nodes})
    if not set(columns).issubset(AT_REPLY):
        raise ValueError("selector depends on measurements outside the early snapshot")
    output, feasible, points, targets = enumerate_leaves(leaves)
    np.testing.assert_array_equal(infer(m["compact"], points).argmax(1), targets)
    dense_bytes = reduce_rows(output)[0]
    count, width, order, tables = reachable_tables(output, feasible)
    layout, states = [], []
    for i, table in zip(order, tables, strict=True):
        layout.append([roots[i], len(states), table.shape[1]])
        states.extend(
            np.where(table < 0, (1 << (8 * width)) - 1, table).ravel().tolist()
        )
    thumb = integer_microradians(m["coefficients"][1:])
    finger = integer_microradians(SHIFTS)
    assert not thumb[0].any()
    offset = int(thumb.min())
    delta = thumb[1:] - offset
    if delta.max() > 65535:
        raise ValueError("motion table needs a wider representation")
    source = ["// Generated by thumb_room_compact.py from the frozen selector."]
    for name, typ, values in (
        ("ROOT", "[u16; 3]", layout),
        ("SPLIT", "[u8; 3]", [[AT_REPLY.index(i), l, r] for i, l, r in nodes]),
        ("CUT", "u32", [int(c.view("u4")) for c in cuts]),
        ("LUT", f"u{width * 8}", states),
        ("MINIMUM", "i32", [offset]),
        ("THUMB", "[u16; 15]", delta.tolist()),
        ("FINGER", "i16", finger.tolist()),
    ):
        source.append(f"pub const {name}: [{typ}; {len(values)}] = [")
        for i in range(0, len(values), 12 if np.ndim(values) == 1 else 1):
            end = i + (12 if np.ndim(values) == 1 else 1)
            source.append("    " + ", ".join(map(str, values[i:end])) + ",")
        source.append("];")
    size = 24 + 7 * len(nodes) + count
    details = {
        "trees": len(roots),
        "input_columns": columns,
        "splits": len(nodes),
        "leaves": list(output.shape),
        "tuples": output.size,
        "feasible_float32": len(points),
        "distinct_choices": len(set(targets)),
        "all_tuple_table_bytes": dense_bytes,
        "lookup_bytes": int(count),
        "selector_bytes": int(size),
        "motion_bytes": delta.size * 2 + 4 + finger.size * 2,
        "scope": "typed arrays only. Excludes executable, shared movement, sensing, decision to regrip, safety and servo.",
    }
    near = []
    for (col, _, _), cut in zip(nodes, cuts, strict=True):
        for v in (np.nextafter(cut, NEG), cut, np.nextafter(cut, POS)):
            a = np.zeros(12, np.float32)
            a[col] = v
            near.append(a)
    samples = np.concatenate([points, np.asarray(near, np.float32).reshape(-1, 12)])
    return "\n".join(source) + "\n", details, samples


def host(source, data):
    with tempfile.TemporaryDirectory(prefix="room-picker-") as root:
        tmp = Path(root)
        config = os.environ | {"THUMB_ROOM_TABLE": str(source.resolve())}
        lib = tmp / "libpicker.rlib"
        tool = tmp / "check"
        cmd = ["rustc", "--edition=2021", "-O", "-D", "warnings"]
        subprocess.run(
            [*cmd, "--crate-type=rlib", HERE / "picker.rs", "-o", lib],
            check=True,
            env=config,
        )
        subprocess.run(
            [*cmd, "--extern", f"picker={lib}", HERE / "check.rs", "-o", tool],
            check=True,
            env=config,
        )
        b = subprocess.run(
            [tool],
            input=np.asarray(data, dtype="<f4").tobytes(),
            capture_output=True,
            check=True,
        ).stdout
    assert len(b) == 4 + len(data) * 64
    return int.from_bytes(b[:4], "little"), np.frombuffer(b[4:], np.uint8).reshape(
        -1, 64
    )


def compare(m, source, details, x):
    invalid = np.zeros((36, 12), np.float32)
    invalid[np.arange(36), np.arange(36) % 12] = np.repeat([POS, NEG, np.nan], 12)
    count, out = host(source, np.vstack((x, invalid)))
    assert count == details["selector_bytes"] + details["motion_bytes"]
    assert (out[len(x) :] == 255).all()
    table = out[: len(x)]
    p, j = divmod(infer(m["compact"], x).argmax(1), 7)
    np.testing.assert_array_equal(table[:, :2], np.c_[p + 1, j])
    np.testing.assert_array_equal(
        table[:, 2:4].view("<i2").ravel(), integer_microradians(SHIFTS)[j]
    )
    np.testing.assert_array_equal(
        table[:, 4:].view("<i4"), integer_microradians(m["coefficients"][1:])[p]
    )
    return {
        "verified_inputs": len(x),
        "rejected_nonfinite": len(invalid),
        "total_bytes": count,
    }


def export(folder, out):
    m = frozen(folder)
    source, details, samples = generate(m)
    path = out / "picker_data.rs"
    path.write_text(source)
    data = {k: compact(dataset(folder, k)["x"]) for k in STAGES}
    all_inputs = np.vstack([samples, *data.values()])
    report = details | compare(m, path, details, all_inputs)
    report["recorded"] = {k: len(a) for k, a in data.items()}
    (out / "compact.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    a = parser.parse_args()
    print(export(a.folder, a.folder))
