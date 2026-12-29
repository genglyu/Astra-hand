"""Proposed offline reward. Ground truth enters here, never the actor."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Costs:
    tracking: float
    support: float
    blocked: float
    overload: float
    effort: float
    movement: float
    correction_rate: float


def reward(cost: Costs, *, dt_s: float, success=False, failure=False) -> float:
    """All costs are normalized to [0,1]. Terminal flags are one-shot events."""
    if not math.isfinite(dt_s) or dt_s <= 0:
        raise ValueError("Invalid interval")
    if success and failure:
        raise ValueError("Conflicting terminal outcomes")
    if not all(0 <= c <= 1 for c in vars(cost).values()):
        raise ValueError("Costs must be finite and normalized")
    rate = (
        cost.tracking
        + 2 * cost.support
        + cost.blocked
        + 2 * cost.overload
        + 0.1 * cost.effort
        + 0.1 * cost.movement
        + 0.2 * cost.correction_rate
    )
    terminal = 5.0 if success else -8.0 if failure else 0.0
    return terminal - dt_s * rate
