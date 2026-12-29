"""Run the learned controller live on the paired bias plus linear drift cases."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from thumb_attention_data import cases
from thumb_attention_trials import run
from thumb_reliable_fit import errors


def check(job):
    case, mode, name = job
    driver, r = run(case, name, thumb_error=errors(mode, case[1]))
    skill = driver.local
    return {
        **r,
        "policy": name,
        "action": skill.action,
        "frames": driver.frames,
        **({"mode": mode, "z": skill.z} if name == "adaptive" else {}),
        "ip_sum": int(skill.total[7, 4]),
        "p1": float(skill.prob[0]),
        "p3": float(skill.prob[1]),
        "fault": float(skill.prob[2]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    jobs = (
        (
            (case, mode, "adaptive")
            for case in cases(1800000, 128)
            for mode in ("both", "fastwalk")
        )
        if args.confirm
        else ((case, "both", "reliable") for case in cases(1600000, 256))
    )
    with ProcessPoolExecutor(args.jobs) as pool, args.out.open("w", newline="") as f:
        for i, row in enumerate(pool.map(check, jobs)):
            if not i:
                w = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                w.writeheader()
            w.writerow(row)
            if i % 200 == 0:
                f.flush()
                print(i, flush=True)
