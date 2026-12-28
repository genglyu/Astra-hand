"""Resume a fixed sensor export after its original writers have stopped.

Only the order in which *different* scenes are submitted is changed. The
pinned trial executor owns the complete trajectory of each placement.
"""

import argparse
import fcntl
import json
import multiprocessing as mp
import os
import shutil
from pathlib import Path

import desk_resume as source
import desk_trial
from pen_protocol import checksum, dump

counter = None


def install(shared):
    global counter
    counter = shared


class Ordered:
    def __init__(self, pending):
        self.pending = pending

    def __len__(self):
        return len(self.pending)

    def __iter__(self):
        while True:
            with counter.get_lock():
                i = counter.value
                counter.value += 1
            if i >= len(self.pending):
                return
            yield self.pending[i]


def collect(opt, pending, worker, cpu):
    os.sched_setaffinity(0, {cpu})
    return len(desk_trial.run(opt, Ordered(pending), worker, opt.moving))


def run(root, kind, workers):
    folder = root / kind
    cfg = json.loads((folder / "protocol.json").read_text())
    assert cfg["isolated_planner"] and not cfg["moving"]
    if (folder / "results.jsonl").exists():
        raise FileExistsError("This batch is finished")
    opt = source.options(kind, folder, cfg)
    opt.samples = True
    (folder / "samples").mkdir(exist_ok=True)
    parts = sorted(folder.glob("part*.jsonl"))
    finished = source.existing(parts, cfg, opt)
    groups = list(dict.fromkeys(c["group"] for c in cfg["cases"]))
    todo = [(i, c) for i, c in enumerate(cfg["cases"]) if i not in finished]
    todo.sort(key=lambda v: (v[1]["pair"], groups.index(v[1]["group"]), v[1]["sign"]))
    first = max((int(p.stem[4:]) for p in parts), default=-1) + 1
    archive = folder / f"resume_{first}"
    while archive.exists():
        first += workers
        archive = folder / f"resume_{first}"
    archive.mkdir()
    dump(
        archive / "history.json",
        {
            "protocol": checksum(folder / "protocol.json"),
            "workers": workers,
            "retained": sorted(finished),
            "submission_order": [i for i, _ in todo],
            "parts": {p.name: checksum(p) for p in parts},
        },
    )
    for i, c in todo:
        for file in [
            folder / source.capture(c),
            *(folder / "samples").glob(f"{i:05d}_*.npz"),
        ]:
            if file.exists():
                shutil.move(file, archive / file.name)
    print(
        f"Retaining {len(finished)} completed placements, submitting {len(todo)} with {workers} workers",
        flush=True,
    )
    if todo:
        ctx = mp.get_context("spawn")
        cpus = sorted(os.sched_getaffinity(0))
        if len(cpus) < workers:
            raise ValueError("Allow one CPU per worker")
        with ctx.Pool(
            workers, initializer=install, initargs=(ctx.Value("i", 0),)
        ) as pool:
            counts = pool.starmap(
                collect, [(opt, todo, first + j, cpus[j]) for j in range(workers)]
            )
        assert sum(counts) == len(todo)
    combined = source.existing(sorted(folder.glob("part*.jsonl")), cfg, opt)
    ordered = [combined[i] for i in range(len(cfg["cases"]))]
    dump(folder / "metrics.json", desk_trial.stats(ordered))
    stage = archive / "results.jsonl"
    stage.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in ordered))
    stage.replace(folder / "results.jsonl")
    print(f"Complete {len(ordered)} placements", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--jobs", type=int, choices=range(1, 7), default=2)
    opt = p.parse_args()
    kind = "/".join(opt.folder.parts[-2:])
    if kind not in ("sweep/planned", "grips/nominal", "grips/random") or not __debug__:
        raise ValueError("Unsupported protocol")
    with (opt.folder / "protocol.json").open() as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(opt.folder.parents[1], kind, opt.jobs)
