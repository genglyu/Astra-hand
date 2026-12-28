"""Cross-check trial identities and the separate motor-only physical audits."""

import argparse
import hashlib
import json

from desk_segments import MESA, OUT, ROOT, digest, dump, paths, split, validate
from desk_signals import capture_name, sample_path


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source(folder, scope):
    p, rows = validate(folder, scope)
    audit = json.loads((folder / "audit.json").read_text())
    assert audit["protocol_sha256"] == digest(folder / "protocol.json")
    assert audit["timestep"] == 0.0005 and audit["gravity"] == [0.0, 0.0, -9.81]
    names = {name.name for name in folder.glob("*.npz")}
    assert names == {x["archive"] for x in audit["cases"]}
    assert len(names) == len(audit["cases"]) == audit["n"]
    files = {
        folder / k: checksum(folder / k)
        for k in ("protocol.json", "results.jsonl", "metrics.json", "audit.json")
    }
    if scope.endswith("sweep"):
        file = folder.parent / "cases.json"
        files[file] = checksum(file)
        assert files[file] == p["case_file"]
    maximum = 0.0
    for item in audit["cases"]:
        row = rows[item["id"]]
        name = capture_name(row["case"])
        assert name == item["archive"]
        file = folder / name
        files[file] = checksum(file)
        assert files[file] == item["sha256"]
        assert len(row["spin"]) == item["turns_scored"]
        assert row["elapsed_ms"] == item["duration_ms"]
        maximum = max(maximum, *item["max_error"].values())
    assert maximum <= 1e-9
    samples = sorted((folder / "samples").glob("*.npz"))
    if scope.startswith("mesa_"):
        assert samples == [
            sample_path(folder, r["id"], s)
            for r in rows
            for s in split(r["events"], r["elapsed_ms"])
            if s.complete
        ]
        for file in samples:
            files[file] = checksum(file)
    lines = [
        f"{sha}  {file.relative_to(ROOT)}\n" for file, sha in sorted(files.items())
    ]
    facts = {
        "placements": len(rows),
        "raw_replayed": len(names),
        "samples": len(samples),
        "physical_replay_ms": audit["total_ms"],
        "max_absolute_error": maximum,
        "mujoco": audit["version"],
        "world_sha256": audit["world"],
        "protocol_sha256": audit["protocol_sha256"],
        "results_sha256": files[folder / "results.jsonl"],
        "files": len(files),
        "bytes": sum(f.stat().st_size for f in files),
        "sha256_of_sorted_entries": hashlib.sha256("".join(lines).encode()).hexdigest(),
    }
    return lines, facts


def run(archived):
    scopes = ["grips", "corners", "sweep"]
    if not archived:
        scopes += ["mesa_sweep", "mesa_grips", "mesa_recovery"]
    records = []
    report = {}
    for scope in scopes:
        for folder in paths(scope):
            lines, facts = source(folder, scope)
            records.extend(lines)
            report[str(folder.relative_to(ROOT))] = facts
            print(
                scope,
                folder.name,
                facts["raw_replayed"],
                facts["samples"],
                facts["max_absolute_error"],
                flush=True,
            )
    assert len(records) == len(set(records))
    if not archived:
        (MESA / "records.sha256").write_text(
            "".join(sorted(records, key=lambda line: line[66:]))
        )
        dump(OUT / "inputs.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archived", action="store_true")
    run(parser.parse_args().archived)
