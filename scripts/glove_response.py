"""Fit a block-diagonal small-motion response from paired angular traces.

Observation rows span the entire hand in OFFLINE identification only.
At run time column j proposes a tiny angular adjustment to the other
joints of j's digit. The wrist and the four other digits are untouchable.
"""

import argparse
from pathlib import Path

import numpy as np

FINGER = np.repeat(np.arange(5), [5, 4, 4, 4, 5])
ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models/glove/single_digit.npz"


def verify(matrix):
    if (
        matrix.shape != (22, 22)
        or not np.isfinite(matrix).all()
        or np.any(matrix[FINGER[:, None] != FINGER[None, :]] != 0.0)
        or np.any(np.diag(matrix) != 0.0)
        or np.any(np.linalg.norm(matrix, axis=0) > 2.5 + 1e-12)
    ):
        raise ValueError("Each helper must be bounded and stay within one digit")


def read_weights(path=WEIGHTS):
    with np.load(path, allow_pickle=False) as data:
        m = data["helpers"]
    verify(m)
    return m


def fit(traces):
    """Ridge projection of the pulse onto same-digit columns.

    Equal cost on the final error of the requested joint and the sum of
    squared responses on all other digits, averaged over time and hands.
    Penalize helper excursion. Reweight large neighbour responses once
    and resolve. Apply the same rule and hyperparameters to all 22 axes.
    """
    count, n, dim, columns = traces.shape
    if (
        count < 2
        or n < 25
        or columns != 22
        or dim != 22
        or not np.isfinite(traces).all()
    ):
        raise ValueError("Incomplete calibration")
    matrix = np.zeros((22, 22))
    for j in range(22):
        other = FINGER != FINGER[j]
        peers = np.flatnonzero(~other & (np.arange(22) != j))
        end = traces[:, -25:, j, :].mean(1)
        response = traces[:, :, other, :]
        b = response[:, :, :, j].copy()
        a = response[:, :, :, peers]
        A = a.reshape(-1, len(peers))
        B = b.reshape(-1)
        terminal = end[:, peers]
        target = 1.0 - end[:, j]
        penalty = 0.001 * np.eye(len(peers))
        weights = np.ones_like(b)
        for iteration in range(2):
            weights = weights / weights.mean()
            Aw = A.T * weights.reshape(-1) / n
            G = Aw @ A + terminal.T @ terminal + count * penalty
            v = terminal.T @ target - Aw @ B
            h = np.linalg.solve(G, v)
            h = h / max(1.0, np.linalg.norm(h) / 2.5)
            if iteration == 0:
                # Emphasize displacements above the 0.1-degree scale.
                weights = 1.0 + ((A @ h + B).reshape(b.shape) / 0.1) ** 2
        matrix[peers, j] = h
    verify(matrix)
    return matrix


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--source",
        type=Path,
        default=ROOT / "outputs/glove/clamped/preload/torsion/responses/coupling",
    )
    p.add_argument("--out", type=Path, default=WEIGHTS)
    opts = p.parse_args()
    trials, seeds = [], []
    for i in range(8):
        with np.load(opts.source / f"response_{i:03}.npz", allow_pickle=False) as d:
            trials.append(d["step_deg"])
            seeds.append(int(d["seed"]))
    if len(set(seeds)) != len(seeds):
        raise ValueError("Repeated identification case")
    matrix = fit(np.stack(trials))
    opts.out.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(opts.out, helpers=matrix, seeds=seeds)
    np.testing.assert_array_equal(read_weights(opts.out), matrix)
    for j in range(22):
        print(j, matrix[FINGER == FINGER[j], j].round(3))


if __name__ == "__main__":
    main()
