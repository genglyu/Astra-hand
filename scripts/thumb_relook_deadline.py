"""Post hoc control for the effect of waiting versus actually using a new frame."""

import argparse
import csv
from pathlib import Path

from thumb_pause_data import write_csv
from thumb_relook_audit import difference, rows
from thumb_relook_data import LATE, jobs, pool
from thumb_relook_rust import execute


def rerun(job):
    folder, case, expected = job
    lag = execute((folder, case, "lagged"))
    blind, _, sensor = execute((folder, case, "matched"), True)
    assert lag["stamp"] == sensor.stamp > 0 and lag["used"] == 0, (
        case,
        lag,
        blind,
        expected,
    )
    assert not sensor.asked and blind["used"] == blind["stamp"] == 0
    for k in (
        "seed",
        "sub",
        "stamp",
        "risk",
        "regrip",
        "extra_x",
        "extra_y",
        "extra_angle",
        "extra_width",
    ):
        assert expected[k] == str(lag[k]), (case, k, expected[k], lag[k])
    for k, v in lag.items():
        if k not in ("policy", "stamp") and not k.startswith("extra_"):
            assert blind[k] == v, (k, case, v, blind[k])
    return lag


def summaries(folder, split, workers=None):
    cases = jobs(split)
    data = rows(folder, split + "_rust.csv")
    base = [a for a in data if a["policy"] == "full"]
    local = [a for a in data if a["policy"] == "local"]
    for a, b, c in zip(base, local, cases, strict=True):
        assert (a["seed"], a["sub"]) == (b["seed"], b["sub"]) == (str(c[0]), str(c[3]))
    # If no exposure was planned the programs follow the original path.
    # Re-run both controls from the beginning of every affected trajectory.
    cases_taken = [
        (folder, c, a) for a, c in zip(base, cases, strict=True) if int(a["stamp"])
    ]
    path = split + "_lagged.csv"
    if workers is not None:
        done = rows(folder, path) if (folder / path).exists() else []
        for i, r in enumerate(done):
            a = cases_taken[i][2]
            assert all(a[k] == r[k] for k in ("seed", "sub", "stamp", "risk", "regrip"))
        with (folder / path).open("a") as f:
            writer = None
            for i, r in enumerate(
                workers.map(rerun, cases_taken[len(done) :], buffersize=8)
            ):
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=r.keys(), lineterminator="\n")
                    if not f.tell():
                        writer.writeheader()
                writer.writerow(r)
                f.flush()
                if i % 50 == 0:
                    print(split, i + len(done), flush=True)
    lagged = iter(rows(folder, path))
    review = []
    for a, b in zip(base, local, strict=True):
        if a["stamp"] != "0":
            r = next(lagged)
            for key in (
                "seed",
                "sub",
                "stamp",
                "risk",
                "regrip",
                "extra_x",
                "extra_y",
                "extra_angle",
                "extra_width",
            ):
                assert r[key] == a[key], (a["seed"], key, r[key], a[key])
            assert r["used"] == "0" and a["used"] == "1"
            if int(a["stamp"]) == LATE:
                assert int(r["action"]) < 8
            if int(a["stamp"]) != LATE or int(b["action"]) < 8:
                for key in (
                    "status",
                    "action",
                    "outcome",
                    "ok",
                    "degrees",
                    "dist_mm",
                    "safe",
                ):
                    assert r[key] == b[key], (r["seed"], key)
        else:
            r = a
            for key in (
                "action",
                "status",
                "outcome",
                "ok",
                "degrees",
                "dist_mm",
                "safe",
            ):
                assert a[key] == b[key]
        review.append((a, b, r))
    assert next(lagged, None) is None
    for sub in sorted({c[3] for c in cases}):
        group = [t for t in review if int(t[0]["sub"]) == sub]
        for stamp in ("all", "40", "100"):
            subset = [t for t in group if stamp == "all" or t[0]["stamp"] == stamp]
            full, immediate, matched = zip(*subset, strict=True)
            ok, now, blind = (
                [int(a["ok"]) for a in v] for v in (full, immediate, matched)
            )
            gain, loss, p = difference(ok, blind)
            yield {
                "split": split,
                "sub": sub,
                "stamp": stamp,
                "n": len(subset),
                "full": sum(ok),
                "immediate": sum(now),
                "matched": sum(blind),
                "views": sum(a["stamp"] != "0" for a in full),
                "revised": sum(b["action"] != r["action"] for _, b, r in subset),
                "changed_by_image": sum(
                    a["action"] != r["action"] for a, _, r in subset
                ),
                "gain": gain,
                "loss": loss,
                "p": p,
                "matched_invalid": sum(r["restored"] == "0" for r in matched),
                "matched_limits": sum(r["safe"] == "0" for r in matched),
                "matched_unknown": sum(r["outcome"] == "unknown" for r in matched),
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("splits", nargs="*")
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    if a.splits:
        with pool(a.jobs) as workers:
            for split in a.splits:
                for group in summaries(a.folder, split, workers):
                    if group["stamp"] == "all":
                        print(group, flush=True)
    else:
        out = [
            r
            for s in ("test", "fine", "confirm", "confirm_fine")
            for r in summaries(a.folder, s)
        ]
        write_csv(a.folder / "deadline.csv", out)
