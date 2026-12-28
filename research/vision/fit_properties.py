"""Fit a convex combination of sensor estimates on RGB development trials only."""

import json

import numpy as np
from calibrate_rgb import development
from calibrated import PARAMETERS, calibrated_model, gain
from observer import replay
from property_filter import ACTOR, CLOCK, COEFFICIENTS, FIELDS, STAGE, digest, evidence
from rgb_development import OUT
from scipy.optimize import minimize


def fit(sources, usable, label):
    # Use equal total weight per placement at this stage. A long visible spell
    # must not give a single repeated pen hundreds of independent votes.
    count = usable.sum((1, 2))
    n = int(np.count_nonzero(count))
    importance = usable / (n * count.clip(1))[:, None, None]
    result = []
    for j in range(3):
        errors = sources[..., j, :] - label[:, j, None, None, None]
        design = (errors * np.sqrt(importance)[..., None]).reshape(-1, 3)
        gram = design.T @ design
        gram /= np.trace(gram)
        # Strict convexity handles the two identical actor columns before
        # revision. The objective and simplex constraints require no search
        # over controller actions, simulation cases, or test thresholds.
        gram += 0.0001 * np.eye(3)
        opt = minimize(
            lambda w, g=gram: (w @ g @ w, 2 * (g @ w)),
            np.full(3, 1.0 / 3),
            jac=True,
            method="SLSQP",
            bounds=[(0, 1)] * 3,
            constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
            options={"ftol": 1.0e-12},
        )
        if not opt.success:
            raise RuntimeError(opt.message)
        result.append(np.round(opt.x, 10).tolist())
    return n, result


def main():
    data = development()
    actor, labels = [], []
    for i in range(216):
        with np.load(OUT / f"{i:04d}.npz") as z:
            actor.append(z["d"])
            labels.append(json.loads(str(z["meta"]))["z"][:3])
    model, params = calibrated_model()
    y = replay(model, data["q"], data["u"], data["px"], data["repeat"])
    y["width"] *= gain(params, CLOCK, y["age"])
    x, valid = evidence(y, np.concatenate(actor))
    stages = [fit(x, valid & (STAGE == s), np.array(labels)) for s in range(3)]
    output = {
        "protocol_sha256": digest(OUT / "protocol.json"),
        "actor_sha256": digest(ACTOR),
        "rgb_sha256": digest(PARAMETERS),
        "training_pairs": 108,
        "eligible_placements": [s[0] for s in stages],
        "stages": ["round_1_before_update", "round_1_after_update", "later_rounds"],
        "fields": FIELDS,
        "sources": ["initial_actor", "current_actor", "observer_mean"],
        "weights": [s[1] for s in stages],
    }
    COEFFICIENTS.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps(output))


if __name__ == "__main__":
    main()
