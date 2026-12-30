"""Reconstruct the three illustrated +5/+6 ms reply pairs from stored exposures.

The displayed cases illustrate distinct effects. They are not a random sample.
The first image is the only replayed measurement. All other readings, motor
targets and effects must match the separately rendered Rust-controlled trial.
"""

import json
from unittest.mock import patch

import numpy as np
import thumb_relook_online
from thumb_defer_live import edition, run
from thumb_defer_render import identical
from thumb_defer_source import new_rows
from thumb_relook_audit import rows
from thumb_room_sim import STEPS

SEEDS = (6323011, 6324583, 6320017)
PROFILES = ("excluded_last", "excluded_expired")


def window(folder):
    scenes = {
        c[0]: (c, np.array(json.loads(row["observation"])))
        for c, row, reached in new_rows(folder, (1,))
        if reached and c[0] in SEEDS
    }
    direct = {
        (int(r["seed"]), r["profile"], int(r["delta"])): r
        for r in rows(folder, "live.csv")
        if r["sub"] == "1" and r["profile"] in PROFILES and int(r["seed"]) in SEEDS
    }
    assert len(direct) == len(SEEDS) * len(PROFILES) * len(STEPS)
    for seed in SEEDS:
        c, first = scenes[seed]
        for profile in PROFILES:
            model, mid = edition(folder, profile)
            for delta in STEPS:
                with patch.object(
                    thumb_relook_online, "visual", return_value=first[:4]
                ) as visual:
                    r, s, tr = run(c, model, profile, delta, keep=True)
                visual.assert_called_once()
                identical(direct[seed, profile, delta], r | {"model": mid})
                assert first[4] == s.choice and r["status"] == "launched"
                assert r["sent"] == -20 and r["permit"] == int(
                    profile == "excluded_last"
                )
                sub = c[3]
                sl = slice((s.launch + 70) * sub, (s.launch + 290) * sub)
                offset = (
                    np.linalg.norm(
                        (tr["q"][sl, 22:25] - tr["pivot"][sl])[:, :2], axis=1
                    ).max()
                    * 1e3
                )
                load = tr["load"][sl]
                share = (load[:, 0] > 0.005).mean()
                other = load[:, 1:].sum(1).max()
                assert (
                    r["coast_deg"] > 210
                    and share > 0.25
                    and other < 0.005
                    and offset < 20
                ) == bool(r["solo"])
                yield {
                    "seed": seed,
                    "sub": sub,
                    "answer_ms": 25 if r["permit"] else 26,
                    **{
                        key: r[key]
                        for key in (
                            "sent",
                            "arrived",
                            "permit",
                            "wait",
                            "method",
                            "program",
                            "finger",
                            "delta",
                            "min_n",
                            "span_mm",
                            "degrees",
                            "coast_deg",
                        )
                    },
                    "thumb_share": float(share),
                    "other_max_n": float(other),
                    "offset_mm": float(offset),
                    **{
                        key: r[key]
                        for key in ("turn", "solo", "stable", "safe", "ok", "output")
                    },
                }
