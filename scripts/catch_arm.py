"""A brief forward adjustment and a delayed palm rotation after release.

These are frozen right-arm position offsets in J27..J33 order, in radians.
Fitted only in simulation. The coin model, initial pose, finger sequence,
wrist camera and reveal tests are all the same as the deep grip baseline.
No flight state, friction or simulated contact data is read here.
"""

import numpy as np
from t800_plan import smooth
from t800_trial import AR

NAME = "catchdrop"
# The first five offsets came from the positional Jacobian pseudoinverse
# at palm point [22,5,73] mm for the proposed local displacement
# [-2.071, 2.291, 8.076] mm. The arm servo does not track it exactly.
ADVANCE = np.array(
    [
        -0.03398208508602107,
        0.0029421222329439503,
        -0.008872253249500564,
        0.034258448066378434,
        0.00034758002527540195,
    ]
)
TURN = np.array(
    [
        0.1383014974592,
        -0.0140853,
        0.0,
        0.0890825025408,
        -0.3319832,
        0.0069328,
        -0.1730895,
    ]
)
FOLLOW = np.array([0.059, 0.0, 0.0, 0.027, -0.171, 0.0, -0.034])
PRESENT = np.array([0.044, 0.0, 0.0, 0.019, -0.12, 0.0, -0.037])


def advance(base):
    path = base.copy()
    p = path[0]
    t = np.arange(len(p))
    p[:, AR] += np.outer(smooth((t - 1361.1037702) / 270.7603024), TURN)
    p[:, AR] += np.outer(smooth((t - 1670.0) / 872.0), FOLLOW - TURN)
    p[:, AR] += np.outer(smooth((t - 3010.0) / 1010.0), PRESENT - FOLLOW)
    p[:, 33] += 0.0761758 * (
        smooth((t - 1380.0) / 216.0) - smooth((t - 1600.0) / 480.0)
    )
    width = 102.9884259
    pulse = smooth((t - 1318.0) / width) - smooth((t - 1318.0 - width) / 319.7695135)
    p[:, AR[:5]] += np.outer(pulse, ADVANCE)
    path[1] = np.gradient(p, axis=0) * 1e3
    path[2] = np.gradient(path[1], axis=0) * 1e3
    np.testing.assert_array_equal(path[:, :1317], base[:, :1317])
    return path
