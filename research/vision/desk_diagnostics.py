"""Descriptive failure timing and costs. No decisions are modified."""

import numpy as np
from desk_score import HEADS
from desk_signals import CLOCK


def incidents(packets, rows, r):
    # Every placement is counted once per outcome even after several spins.
    ids = np.array([p.serial for p in packets])
    turn = np.array([p.spin.turn for p in packets])
    truth = np.array([rows[p.serial]["case"]["sign"] * p.order for p in packets])
    stage = {
        "initial": (turn[:, None] == 0) & (CLOCK < 240),
        "first_arc": (turn[:, None] == 0) & (CLOCK >= 240) & (CLOCK < 720),
        "after_update": (turn[:, None] == 0) & (CLOCK >= 720) & (CLOCK < 2640),
        "brake": (turn[:, None] == 0) & (CLOCK >= 2640),
        "later_turns": np.broadcast_to(turn[:, None] != 0, r.sign.shape),
    }
    assert np.all(sum(stage.values()) == 1)

    def count(mask):
        return int(np.unique(ids[mask.any(1)]).size)

    output = {}
    for head, raw in zip(HEADS, (r.sign, r.report), strict=True):
        active = raw != 0
        good = raw * truth[:, None] > 0
        wrong = raw * truth[:, None] < 0
        timing = {}
        for k, mask in stage.items():
            timing[k] = {
                "issued": count(active & mask),
                "wrong": count(wrong & mask),
                "wrong_ticks": int((wrong & mask).sum()),
            }
        errors = np.unique(ids[wrong.any(1)])
        returned = last_wrong = 0
        longest = 0
        for i in errors:
            fail = np.flatnonzero(wrong[ids == i])
            correct = np.flatnonzero(good[ids == i])
            returned += int(bool(len(correct)) and correct[-1] > fail[0])
            last_wrong += int(not len(correct) or fail[-1] > correct[-1])
            for vector in wrong[ids == i]:
                runs = np.diff(np.r_[0, vector.astype(int), 0])
                spans = np.flatnonzero(runs < 0) - np.flatnonzero(runs > 0)
                longest = max(longest, int(spans.max(initial=0)))
        output[head] = {
            "affected_cases": len(errors),
            "wrong_ticks": int(wrong.sum()),
            "later_correct": returned,
            "last_emitted_wrong": last_wrong,
            "longest_bad_run_ticks_within_one_round": longest,
            "first_wrong_at_age_40_or_less": sum(
                int(r.y["age"][ids == i][wrong[ids == i]][0] <= 40) for i in errors
            ),
            "phases": timing,
        }
    return output


def tradeoff(fields, rows, spins, r, packets):
    with_input = [x for x in fields if x["saved"]]
    silent = [x for x in with_input if not x["memory_ever"]]
    blocked = {
        i
        for i, series in enumerate(spins)
        if any(s.first and s.complete for s in series)
        and all(abs(s.event["before"][1]) < 2 for s in series if s.first and s.complete)
    }
    locked = [x for x in with_input if x["id"] in blocked]
    assert all(x in silent for x in locked)
    ids = np.array([p.serial for p in packets])
    lost = 0
    actor_recovered = 0
    late_mistakes = 0
    for x in locked:
        claimed = False
        correct = True
        for s in spins[x["id"]]:
            if not s.first or not s.complete:
                continue
            offset = s.event["after"][1] * s.event["direction"]
            if abs(offset) >= 6:
                claimed = True
                correct &= offset * x["sign"] > 0
        actor_recovered += int(claimed)
        late_mistakes += int(claimed and not correct)
        lost += int(bool(r.used[ids == x["id"]].any()))
    first_stop = {}
    for rule in ("old_angles", "rgb", "fusion"):
        missing = [
            x
            for x in with_input
            if not x[rule + "_round"] and x["verified_at_least_once"]
        ]
        called = [x for x in with_input if x[rule + "_round"]]
        prior_only = [x["id"] for x in called if x[rule + "_prior_invalid"]]
        bad = []
        for x in called:
            if not x[rule + "_wrong_local"]:
                continue
            serial = x["id"]
            at = x[rule + "_round"] - 1
            label = rows[serial]["spin"][at]
            bad.append(
                {
                    "id": serial,
                    "round": at + 1,
                    "also_invalid_prefix": bool(x[rule + "_both_invalid"]),
                    "reasons": label["reasons"],
                }
            )
        first_stop[rule] = {
            "missed_after_abstention": len(missing),
            "prior_invalid_only": prior_only,
            "false_local": bad,
        }
    return {
        "observed": len(with_input),
        "memory_silent": len(silent),
        "all_segments_locked": len(locked),
        "locked_but_other_properties_available": lost,
        "locked_revision_over_threshold": actor_recovered,
        "of_which_wrong": late_mistakes,
        "silent_with_sensor_correct_only": sum(
            x["sensor_ever"] and not x["sensor_wrong"] for x in silent
        ),
        "silent_with_sensor_errors": sum(x["sensor_wrong"] for x in silent),
        "silent_with_sensor_also_silent": sum(not x["sensor_ever"] for x in silent),
        "stop_failures": first_stop,
    }
