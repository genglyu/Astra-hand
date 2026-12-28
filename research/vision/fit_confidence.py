"""Fit a regularized decision on independent RGB development scenes only."""

import json
from pathlib import Path

import numpy as np
from calibrate_rgb import development, first_approval
from calibrated import PARAMETERS, calibrated_model
from confidence import indicators, probability
from dataset import FROZEN
from evaluate import frozen
from observer import replay
from pen_protocol import checksum
from rgb_development import OUT
from scipy.optimize import minimize
from turn_sense import sigmoid

SAVE = Path(__file__).parent / "confidence.npz"


def fit(x, target):
    mean = x.mean(0)
    scale = np.maximum(x.std(0), 1e-5)
    design = np.column_stack([np.ones(len(x)), ((x - mean) / scale).clip(-4, 4)])

    def loss(coef):
        value = design @ coef
        reg = 1.5 * coef[1:] @ coef[1:]
        nll = (np.logaddexp(0, value) - value * target).sum()
        gradient = (sigmoid(value) - target) @ design
        gradient[1:] += 3 * coef[1:]
        return nll + reg, gradient

    result = minimize(loss, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B")
    assert result.success, result.message
    return {
        "mean": mean,
        "scale": scale,
        "weight": result.x[1:],
        "intercept": result.x[0],
    }


def main():
    d = development()
    prior = dict(np.load(FROZEN))
    model, _ = calibrated_model()
    with_estimates = []
    for i in range(216):
        with np.load(OUT / f"{i:04d}.npz") as z:
            with_estimates.append(z["d"])
    q, u, px, again = [d[k] for k in ("q", "u", "px", "repeat")]
    y = replay(model, q, u, px, again)
    old, _ = frozen(prior, q, u, px, again, np.concatenate(with_estimates))
    x, eligible = indicators(model, y, old, q, u)
    success = d["success"][:, -1].astype(bool)
    # Split by whole paired scenes. Each fold contains both camera conditions
    # and balanced proportions of the three predeclared pen families.
    fold = np.arange(len(x)) // 6 % 3
    score = np.zeros(len(x))
    for k in range(3):
        fit_on = (fold != k) & eligible
        params = fit(x[fit_on], success[fit_on])
        score[fold == k] = probability(params, x[fold == k])
    result = first_approval({"eligible": eligible, "score": score}, success)
    final = fit(x[eligible], success[eligible])
    np.savez(
        SAVE,
        **final,
        **result,
        protocol_sha256=checksum(OUT / "protocol.json"),
        calibration_sha256=checksum(PARAMETERS),
        prior_sha256=checksum(FROZEN),
    )
    print(
        json.dumps(
            {
                "dev_scenes": 108,
                "eligible": int(eligible.sum()),
                "eligible_local_successes": int((eligible & success).sum()),
                "cross_validation": result,
                "sha256": checksum(SAVE),
            }
        )
    )


if __name__ == "__main__":
    main()
