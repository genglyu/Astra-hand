"""Fixed-wrist spatial inverse dynamics, using only NumPy.

All 22 joints have local Z hinges at their body origins. The offline
exporter merges all fixed attachments into their parent spatial inertia.
Vectors use [angular velocity, linear velocity]. Gravity is in the base
frame, with a stationary support. The forward pass propagates desired
kinematics. The return pass sums wrenches upstream. No contact force input.
"""

import numpy as np


class HandTree:
    def __init__(self, table):
        self.parent = table["parent"]
        self.X0 = table["X0"]
        self.inertia = table["inertia"]
        self.rotor = table["armature"]
        self.viscous = table["damping"]
        self.gravity = table["gravity"]
        n = len(self.parent)
        depth = np.zeros(n + 1, int)
        for k, p in enumerate(self.parent):
            if p != n and not 0 <= p < k:
                raise ValueError("Parent must precede finger joint.")
            depth[k] = depth[p] + 1
        self.levels = []
        for level in range(1, depth.max() + 1):
            joints = np.flatnonzero(depth[:n] == level)
            parent = self.parent[joints]
            if level > 1 and len(np.unique(parent)) != len(parent):
                raise ValueError("Only five independent finger chains are supported.")
            self.levels.append((joints, parent))

    def torque(self, q, v, a):
        # X(q) = diag(Rz(-q),Rz(-q)) X0.
        x = self.X0.copy()
        c = np.cos(q)[:, None]
        s = np.sin(q)[:, None]
        for k in (0, 3):
            x[:, k] = c * self.X0[:, k] + s * self.X0[:, k + 1]
            x[:, k + 1] = c * self.X0[:, k + 1] - s * self.X0[:, k]
        motion = np.zeros((len(q) + 1, 6))
        acc = np.zeros_like(motion)
        acc[-1, 3:] = -self.gravity
        for j, p in self.levels:
            X = x[j]
            motion[j] = np.matmul(X, motion[p, :, None])[:, :, 0]
            motion[j, 2] += v[j]
            acc[j] = np.matmul(X, acc[p, :, None])[:, :, 0]
        # Bias terms must propagate through the same chain as acceleration.
        bias = np.zeros_like(motion)
        bias[:-1, 0] = motion[:-1, 1] * v
        bias[:-1, 1] = -motion[:-1, 0] * v
        bias[:-1, 2] = a
        bias[:-1, 3] = motion[:-1, 4] * v
        bias[:-1, 4] = -motion[:-1, 3] * v
        for j, p in self.levels[1:]:
            bias[j] += np.matmul(x[j], bias[p, :, None])[:, :, 0]
        u = motion[:-1]
        h = np.matmul(self.inertia, u[:, :, None])[:, :, 0]
        f = np.matmul(self.inertia, (acc[:-1] + bias[:-1])[:, :, None])[:, :, 0]
        # dual spatial cross product of velocity and momentum
        wx, wy, wz, vx, vy, vz = u.T
        hx, hy, hz, px, py, pz = h.T
        f[:, 0] += wy * hz - wz * hy + vy * pz - vz * py
        f[:, 1] += wz * hx - wx * hz + vz * px - vx * pz
        f[:, 2] += wx * hy - wy * hx + vx * py - vy * px
        f[:, 3] += wy * pz - wz * py
        f[:, 4] += wz * px - wx * pz
        f[:, 5] += wx * py - wy * px
        for j, p in reversed(self.levels[1:]):
            f[p] += np.matmul(x[j].swapaxes(1, 2), f[j, :, None])[:, :, 0]
        return f[:, 2] + self.rotor * a + self.viscous * v
