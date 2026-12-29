"""An unfiltered set of new starting conditions, including short waits and vetoes."""

import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path

from thumb_relook_audit import rows
from thumb_relook_data import REPORT, branch, cases, pool
from thumb_relook_pair import observed, replay, validate

SUBSTEPS = (1, 2, 4)


def inputs(subs=SUBSTEPS):
    return [c for sub in subs for c in cases("room", sub)]


def check(c, r):
    assert (c[0], c[3], c[4], c[5]) == tuple(
        int(r[k]) for k in ("seed", "sub", "delay", "eta")
    )
    assert (r["group"], r["noise"]) == c[1:3]
    assert r["policy"] == "local" and int(r["hold"]) == branch(c)
    assert r["stamp"] == r["used"] == "0"
    assert (r["outcome"] == "unknown") == (r["status"] != "launched")
    assert int(r["ok"]) == int(r["outcome"] == "success")
    if r["status"] == "launched":
        assert int(r["writes"]) == int(r["launch"]) + 1040 and r["first"] == "1"
    if branch(c):
        return validate(c, r)
    assert r["regrip"] == "0" and not r["x"]
    return False


def census(folder, subs=SUBSTEPS):
    for sub in subs:
        yield from zip(
            cases("room", sub), rows(folder, f"starts_{sub}.csv"), strict=True
        )


def reached(folder, subs=SUBSTEPS):
    return [(c, r) for c, r in census(folder, subs) if check(c, r)]


@lru_cache
def camera_check():
    """Render a reference image in each process before admitting new episodes."""
    from OpenGL.GL import GL_RENDERER, GL_VERSION, glGetString

    c, r = next(observed(REPORT, "practice"))
    y = replay((REPORT, c, None))
    if y["x"] != r["x"]:
        raise RuntimeError(
            "rendered observation differs from the reference. Check EGL backend."
        )
    return {
        "renderer": glGetString(GL_RENDERER).decode(),
        "gl": glGetString(GL_VERSION).decode(),
        "seed": c[0],
        "features": json.loads(y["x"])[-21:-17],
    }


def run(c):
    info = camera_check()
    result = replay((REPORT, c, None))
    return info, result


def collect(folder, n, subs):
    folder.mkdir(exist_ok=True, parents=True)
    identity = folder / "camera.json"
    with pool(n) as workers:
        for sub in subs:
            path = folder / f"starts_{sub}.csv"
            done = rows(folder, path.name) if path.exists() else []
            work = inputs([sub])
            for i, r in enumerate(done):
                check(work[i], r)
            writer = None
            with path.open("a") as out:
                for i, (info, result) in enumerate(
                    workers.map(run, work[len(done) :], buffersize=n * 3), len(done)
                ):
                    if not identity.exists():
                        identity.write_text(json.dumps(info, indent=2) + "\n")
                    assert info == json.loads(identity.read_text())
                    check(
                        work[i],
                        {k: str(v) if v is not None else "" for k, v in result.items()},
                    )
                    if writer is None:
                        writer = csv.DictWriter(out, list(result), lineterminator="\n")
                        if not out.tell():
                            writer.writeheader()
                    writer.writerow(result)
                    out.flush()
                    if (i + 1) % 100 == 0 or i == 0:
                        print("baseline", sub, i + 1, len(work), flush=True)
            assert len(rows(folder, path.name)) == len(work)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument(
        "--sub", type=int, choices=SUBSTEPS, nargs="+", default=SUBSTEPS
    )
    args = parser.parse_args()
    collect(args.folder, args.jobs, args.sub)
