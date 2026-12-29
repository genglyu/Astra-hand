"""Read-only check of the three paused experiments. No simulator or renderer."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def expected(name, plan):
    for case in plan["cases"]:
        if name == "reference":
            # All masses and conditions for a given hand form one unit.
            yield case, case.split("_")[2]
        else:
            signs = (-1, 1) if name == "bench" else (case["sign"],)
            group = case["group"] + "_" + str(case["pair"]).zfill(3)
            for s in signs:
                for mode in case["modes"] if name == "bench" else plan["modes"]:
                    yield f"{group}_{s:+}_{mode}", group


def inventory(name, root):
    folder = root / (
        "outputs/glove/prop191/reference"
        if name == "reference"
        else "outputs/research/spiral/" + name
    )
    files = folder / "trials"
    path = folder / "protocol.json"
    plan = json.loads(path.read_text())
    for n, checksum in plan.get("scripts", plan.get("implementations")).items():
        script = (
            root / "scripts" / (("glove_" if name == "reference" else "") + n + ".py")
        )
        if sha(script) != checksum:
            raise ValueError(f"Frozen source differs: {script}")
    keys = dict(expected(name, plan))
    complete = {p.stem for p in files.glob("*.json")}
    if not complete <= keys.keys():
        raise ValueError("Unexpected case keys")
    planned = Counter(keys.values())
    finished = Counter(keys[k] for k in complete)
    groups = {g for g in planned if finished[g] == planned[g]}
    rows = []
    captures = set()
    counts = defaultdict(Counter)
    for key, g in keys.items():
        active = key in complete
        ticket = files / (key + ".json")
        digest = ""
        if active:
            r = json.loads(ticket.read_text())
            digest = r.get(
                {
                    "reference": "archive_sha256",
                    "bench": "trace_sha256",
                    "desk": "tape",
                }[name],
                "",
            )
            if name != "reference" or r["unit"] == 0:
                if not digest or sha(ticket.with_suffix(".npz")) != digest:
                    raise ValueError(f"Trace mismatch: {key}")
                captures.add(key)
            if g in groups:
                if name == "reference":
                    label = f"{r['shape']}_{r['grams']}_{r['method']}"
                    passed = r["success"]
                else:
                    label = g.split("_")[0] + "_" + r["mode"]
                    passed = (
                        any(s["qualified"] for s in r["attempts"])
                        if name == "bench"
                        else r["confirmed_success"]
                    )
                counts[label]["passed"] += int(passed)
                counts[label]["total"] += 1
        rows.append(
            [
                name,
                key,
                int(active),
                int(g in groups),
                sha(ticket) if active else "",
                digest,
            ]
        )
    if {p.stem for p in files.glob("*.npz")} != captures:
        raise ValueError("Unpaired capture in " + str(files))
    info = {
        "protocol": sha(path),
        "seed": plan["seed"],
        "planned": len(keys),
        "saved": len(complete),
        "pending": len(keys) - len(complete),
        "complete_blocks": len(groups),
        "included": sum(planned[g] for g in groups),
        "verified_tapes": len(captures),
        "counts_in_complete_blocks": dict(sorted(counts.items())),
    }
    return rows, info


def main(o):
    index = [["study", "key", "saved", "complete_block", "row_sha256", "tape_sha256"]]
    status = {}
    for name in ("reference", "bench", "desk"):
        rows, info = inventory(
            name, o.elastic if name == "reference" and o.elastic else o.main
        )
        index.extend(rows)
        status[name] = info
        print(
            name,
            info["saved"],
            info["planned"],
            info["included"],
            info["verified_tapes"],
            flush=True,
        )
    if o.out:
        o.out.mkdir(exist_ok=True, parents=True)
        with (o.out / "index.csv").open("w", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows(index)
        (o.out / "progress.json").write_text(json.dumps(status, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--main", type=Path, default=ROOT, help="Project root for all three experiments"
    )
    p.add_argument(
        "--elastic", type=Path, help="Optional separate root for legacy hold archives"
    )
    p.add_argument("--out", type=Path)
    main(p.parse_args())
