"""Separate motion inside a trimmed finger from motion transmitted to another finger."""

import argparse
from dataclasses import asdict, dataclass
from multiprocessing import get_context

import numpy as np
from glove_cycles import block
from glove_isolation import OUT
from glove_model import write_json
from glove_phase import DIGIT
from glove_reopen import conditions
from glove_reserve import collect
from glove_settle import Terminal, measurements
from glove_trim import START

AXES = (4, 11, 15, 20)


@dataclass(frozen=True)
class Limited(Terminal):
    only_axis: int | None = None


def simulate(item, method):
    t = Limited(
        **asdict(item),
        stop_settle=None if method == "raw" else "local",
        only_axis=method if isinstance(method, int) else None,
    )
    state = {}

    def read(c, x, r):
        row = measurements(c, x, r)
        start = r["stop"] + START
        for name in ("q", "tau", "command", "feed", "passive"):
            state[name] = r[name][start:, :22].copy()
        return row

    return collect(t, "fitted", 0, diagnose=read), state


def compare(baseline, candidate, mask):
    changes = {}
    for name in baseline:
        delta = abs(candidate[name] - baseline[name])[:, mask]
        if name in ("q", "command"):
            delta = np.rad2deg(delta)
        changes[name] = delta.max(0).tolist()
    return changes


def run(job):
    i, c = job
    item = conditions(c, "sudden", 120, False)
    blank, raw = simulate(item, "raw")
    full, active = simulate(item, "all")
    out = {"raw": blank, "all": full}
    labels = ("release_pose_sha256", "release_drive_sha256", "command_sha256")
    for j in AXES:
        trial, tuned = simulate(item, j)
        finger = DIGIT == DIGIT[j]
        quiet = ~np.isin(DIGIT, DIGIT[list(AXES)])
        together = compare(active, tuned, finger)
        common = compare(active, raw, quiet)
        out[str(j)] = {
            "row": trial,
            "only": compare(raw, tuned, np.arange(22)),
            "together": together,
            "quiet": common,
        }
        if any(trial[k] != blank[k] or full[k] != blank[k] for k in labels):
            raise ValueError(f"Unmatched release phase {i} {j}")
        print(
            i,
            j,
            *[
                round(x, 12)
                for x in (
                    out[str(j)]["only"]["q"][j],
                    max(np.array(out[str(j)]["only"]["q"])[~finger]),
                    max(together["q"]),
                    max(common["q"]),
                )
            ],
            flush=True,
        )
    return f"{i:03}", out


def main(opt):
    root = OUT / "buffer/neighbor"
    trials = {}
    with get_context("spawn").Pool(opt.jobs) as pool:
        for key, data in pool.imap_unordered(run, block("cylinder", 16, 15479310)):
            write_json(root / (key + ".json"), data)
            trials[key] = data
    write_json(root / "metrics.json", dict(sorted(trials.items())))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=2)
    main(p.parse_args())
