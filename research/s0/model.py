"""Offline Wave 01 policy prototype. No device, simulator, weights or trainer."""

from enum import IntEnum

import torch
from torch import Tensor, nn

AXES = 22
LAGS_MS = (0, 2, 4, 8, 16, 32, 48, 64)


class Intent(IntEnum):
    TRACK = 0
    ENGAGE = 1
    RETAIN = 2
    YIELD = 3
    RELEASE = 4


def history(q: Tensor, sent: Tensor, ticks: Tensor) -> Tensor:
    """Pack one contiguous 1 ms recording. Command t follows measurement t."""
    if q.ndim != 2 or q.shape[1] != AXES or q.shape != sent.shape:
        raise ValueError("Expected aligned [time,22] recordings")
    if ticks.ndim != 1 or ticks.dtype != torch.long or not ticks.numel():
        raise ValueError("Specify nonempty integer indices")
    if ticks.min() <= max(LAGS_MS) or ticks.max() >= len(q):
        raise ValueError("Incomplete causal history")
    idx = ticks[:, None] - ticks.new_tensor(LAGS_MS)
    angles, prev = q[idx], sent[idx - 1]
    return torch.stack((angles, prev, prev - angles), -1).transpose(1, 2)


def require_vectors(*vectors: Tensor) -> None:
    shape = vectors[0].shape
    if (
        len(shape) != 2
        or shape[1] != AXES
        or any(
            v.shape != shape or not v.is_floating_point() or not torch.isfinite(v).all()
            for v in vectors
        )
    ):
        raise ValueError("Expected finite floating-point [batch,22] vectors")


class HandS0(nn.Module):
    """Shared temporal encoder, whole-hand fusion and prediction heads."""

    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Linear(3 * len(LAGS_MS) + 3, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU()
        )
        self.fuse = nn.Sequential(
            nn.Linear(AXES * 16 + len(Intent), 96),
            nn.SiLU(),
            nn.Linear(96, 64),
            nn.SiLU(),
        )
        self.actor = nn.Linear(64, AXES)
        self.contact = nn.Linear(64, 5)
        self.loss_risk = nn.Linear(64, 1)
        # Initial deterministic policy exactly follows the reference.
        nn.init.zeros_(self.actor.weight)
        nn.init.zeros_(self.actor.bias)

    def forward(self, past, ref, lower, upper, intent):
        """Return normalized action means and *uncalibrated* auxiliary logits."""
        require_vectors(ref, lower, upper)
        if (
            past.shape != (len(ref), AXES, len(LAGS_MS), 3)
            or not torch.isfinite(past).all()
        ):
            raise ValueError("Invalid history")
        if (lower > 0).any() or (upper < 0).any():
            raise ValueError("Residual interval must contain zero")
        if (
            intent.shape != (len(ref),)
            or intent.dtype != torch.long
            or ((intent < 0) | (intent >= len(Intent))).any()
        ):
            raise ValueError("Unknown intent")
        goal = torch.stack((ref - past[:, :, 0, 0], lower, upper), -1)
        local = self.encode(torch.cat((past.flatten(2), goal), -1))
        mode = nn.functional.one_hot(intent, len(Intent)).to(ref.dtype)
        state = self.fuse(torch.cat((local.flatten(1), mode), -1))
        return self.actor(state).tanh(), self.contact(state), self.loss_risk(state)


def project(action, ref, lower, upper, previous, q_min, q_max, step):
    """Intersect relative authority, position and per-tick command change, in rad.

    A rejected batch requires the caller to stop normal policy processing.
    This offline check does not establish physical feasibility or braking.
    """
    require_vectors(action, ref, lower, upper, previous, q_min, q_max, step)
    if (
        (lower > 0)
        | (upper < 0)
        | (q_min >= q_max)
        | (step < 0)
        | (ref < q_min)
        | (ref > q_max)
        | (previous < q_min)
        | (previous > q_max)
        | (action.abs() > 1)
    ).any():
        raise ValueError("Invalid action, position or bounds")
    lo = torch.maximum(ref + lower, torch.maximum(q_min, previous - step))
    hi = torch.minimum(ref + upper, torch.minimum(q_max, previous + step))
    if (lo > hi).any():
        raise ValueError("No feasible command")
    delta = action * torch.where(action >= 0, upper, -lower)
    return (ref + delta).clamp(lo, hi)
