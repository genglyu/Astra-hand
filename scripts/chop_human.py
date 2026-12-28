"""Re-fit 2D chopstick orientation from the measured scanlines of the public demo.

Source: https://www.bilibili.com/video/BV1rg41137AS/?t=7
The project contains line measurements only. --frames accepts a directory of
local 904 x 509 player captures named detail_7.75.jpg, etc. They are not needed
to reproduce the fits. The crop and brightness cut are specific to this shot.
"""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
from chop_model import OUT
from PIL import Image

TIMES = (7.75, 7.95, 8.15, 8.35, 8.55, 8.75, 8.95, 9.15, 9.30)
LEVELS = (151, 172, 182, 198)
LAYOUT = "seconds,threshold,row,upper_x,lower_x"
CSV = "seconds,nrows,upper_deg,lower_deg,upper_x235,lower_x235"
# Frame at 146 s in https://www.bilibili.com/video/BV1Te4y1p7tN/?t=146
# Approximate tail, thumb center and tip on a 904 x 509 player view.
HOLD = np.array([(733, 265), (543, 231), (119, 141)], float)


def hold_fraction(points):
    """Screen projection only. The thumb obscures the exact contact patch."""
    tail, thumb, tip = points
    axis = tip - tail
    return float((thumb - tail) @ axis / (axis @ axis))


def hold_range(pixels=10):
    # Sensitivity check at 64 corners, not a statistical confidence interval.
    values = [
        hold_fraction(HOLD + np.reshape(signs, HOLD.shape))
        for signs in product((-pixels, pixels), repeat=HOLD.size)
    ]
    return min(values), max(values)


def measure(folder):
    for stamp in TIMES:
        with Image.open(folder / f"detail_{stamp:.2f}.jpg") as im:
            if im.size != (904, 509):
                raise ValueError(f"Unexpected player size {im.size}")
            gray = np.asarray(im.convert("RGB"))[84:424, 325:579].mean(axis=-1)
        for level in LEVELS:
            for row in range(210, 274):
                ix = np.where(gray[row, :132] > level)[0]
                runs = [
                    s
                    for s in np.split(ix, np.flatnonzero(np.diff(ix) > 1) + 1)
                    if 2 <= len(s) <= 10
                ]
                if len(runs) == 2:
                    yield stamp, level, row, runs[0].mean(), runs[1].mean()


def compute(lines, threshold=172):
    output = []
    for t in TIMES:
        a = lines[(lines[:, 0] == t) & (lines[:, 1] == threshold), 2:]
        if len(a) < 12:
            raise ValueError(f"Not enough visible shaft pixels at {t}")
        slope, intercept = np.polyfit(a[:, 0], a[:, 1:], 1)
        output.append(
            (t, len(a), *np.rad2deg(np.arctan(-slope)), *(slope * 235 + intercept))
        )
    return np.array(output)


def check():
    fraction = hold_fraction(HOLD)
    low, high = hold_range()
    assert 0.30 < fraction < 0.32 and low < fraction < high
    print(
        f"Projected distance from tail {fraction:.1%}, "
        f"64 labeling perturbations of ±10 px give {low:.1%} to {high:.1%}"
    )
    data = np.loadtxt(OUT / "human_lines.csv", delimiter=",", skiprows=1)
    ref = np.loadtxt(OUT / "human_angles.csv", delimiter=",", skiprows=1)
    np.testing.assert_allclose(compute(data), ref, rtol=0.0, atol=0.000051)
    for level in LEVELS:
        y = compute(data, level)
        print(
            "intensity",
            level,
            "closure 7.95 to 8.15s, absolute projected changes in degrees",
            abs(y[1, 2:4] - y[2, 2:4]).round(3),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--frames", type=Path, help="Optional directory of study frames to re-measure"
    )
    args = p.parse_args()
    if args.frames:
        samples = np.array(list(measure(args.frames)))
        rows = compute(samples)
        OUT.mkdir(parents=True, exist_ok=True)
        np.savetxt(
            OUT / "human_lines.csv",
            samples,
            delimiter=",",
            fmt=["%.2f", "%d", "%d", "%.1f", "%.1f"],
            header=LAYOUT,
            comments="",
        )
        np.savetxt(
            OUT / "human_angles.csv",
            rows,
            delimiter=",",
            fmt="%.4f",
            header=CSV,
            comments="",
        )
    check()
