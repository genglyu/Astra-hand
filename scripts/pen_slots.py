"""Use a common joint ordering to train PPO for distinct initial finger pairs.

The original simulator, meshes, friction, inertia, gravity and exposure geometry
are unmodified. The coordinate change only permutes finger channels and shifts
the local origin of the grasp. Every simulation command is in vendor order.
"""

import numpy as np
from hand import ROOT
from pen_lab import Q0, SOURCE, Batch
from spin import HIGH, LOW, SPEED, placement

PERM = np.array(
    [0, 1, 2, 3, 4, 13, 14, 15, 16, 18, 19, 20, 21, 5, 6, 7, 8, 17, 9, 10, 11, 12]
)
UPPER = placement(0)[0]
OFFSET = Q0[:22] - UPPER[:22][PERM]
SHIFT = UPPER[22:25] - Q0[22:25]
REF = ROOT / "models/spin_0.npz"

assert np.array_equal(PERM[PERM], np.arange(22))
assert np.array_equal(SPEED[PERM], SPEED)


def physical(u):
    return (u - OFFSET)[..., PERM]


def logical(u):
    return u[..., PERM] + OFFSET


def state(x):
    v = x.copy()
    v[..., 1:23] = physical(x[..., 1:23])
    v[..., 23:26] += SHIFT
    v[..., 30:52] = x[..., 30:52][..., PERM]
    return v


class UpperBatch(Batch):
    upper = True

    def rollout(self, idx, x, commands):
        u = np.clip(physical(commands), LOW, HIGH)
        s, r = super().rollout(idx, state(x), u)
        s[:, :, 1:23] = logical(s[:, :, 1:23])
        s[:, :, 23:26] -= SHIFT
        s[:, :, 30:52] = s[:, :, 30:52][:, :, PERM]
        r[:, :, 4:26] = r[:, :, 4:26][:, :, PERM]
        return s, r


def training_setup(opt):
    return UpperBatch(opt.jobs) if opt.upper else Batch(opt.jobs)


def lab_for(net, jobs):
    return UpperBatch(jobs) if net.get("upper", False) else Batch(jobs)


def reference(upper):
    ref = dict(np.load(REF if upper else SOURCE))
    if upper:
        for key in ["pre", "entry", "steer", "brake"]:
            ref[key] = logical(ref[key])
    return ref


def project(q, upper=False):
    from spin_bank import project as sensor

    if upper:
        q = q.copy()
        q[..., 22:25] += SHIFT
    return sensor(q)
