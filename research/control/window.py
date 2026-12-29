"""Offline timing contract for a local skill request. No motion authority."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Window:
    resource: str
    generation: int
    sequence: int
    valid_from_ns: int
    valid_until_ns: int


@dataclass(frozen=True)
class Evidence:
    name: str
    generation: int
    sample_ns: int
    arrival_ns: int
    lifetime_ns: int


def check_window(
    request: Window,
    *,
    resource: str,
    generation: int,
    last_sequence: int,
    now_ns: int,
    effect_end_ns: int,
    required: frozenset[str],
    evidence: tuple[Evidence, ...],
) -> None:
    """Check one proposal, in one local monotonic clock, before arbitration.

    Required streams and evidence lifetimes come from the local profile.
    The single writer commits last_sequence only on acceptance.
    """
    times = [
        now_ns,
        effect_end_ns,
        request.valid_from_ns,
        request.valid_until_ns,
        generation,
        request.generation,
        request.sequence,
    ]
    for e in evidence:
        times.extend([e.generation, e.sample_ns, e.arrival_ns, e.lifetime_ns])
    if (
        any(type(n) is not int or n < 0 for n in times)
        or type(last_sequence) is not int
        or last_sequence < -1
    ):
        raise ValueError("Invalid integer clock or counter")
    if not resource or request.resource != resource or request.generation != generation:
        raise ValueError("Wrong resource or generation")
    if request.sequence <= last_sequence:
        raise ValueError("Repeated or out-of-order request")
    if not request.valid_from_ns <= now_ns < effect_end_ns < request.valid_until_ns:
        raise ValueError("Outside command window")
    if (
        not required
        or {e.name for e in evidence} != required
        or len(evidence) != len(required)
    ):
        raise ValueError("Missing, duplicate or unexpected evidence")
    for e in evidence:
        if e.generation != generation or not e.sample_ns <= e.arrival_ns <= now_ns:
            raise ValueError("Unavailable observation")
        if effect_end_ns >= e.sample_ns + e.lifetime_ns:
            raise ValueError("Observation expires before or at effect end")
