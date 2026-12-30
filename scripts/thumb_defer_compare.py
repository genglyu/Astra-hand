"""Read frozen weights. Replay the clock before looking up physical outcomes.

This vectorized implementation is checked against Review and fresh Rust writes.
The simulations have ten possible continuations each, not ten independent cases.
"""

import numpy as np
from thumb_defer_live import PROFILES, VARIANTS, edition
from thumb_defer_policy import (
    CAMERA,
    EARLY,
    FULL,
    GATES,
    STEP,
    Setting,
    choose,
    request,
    score,
)
from thumb_defer_source import CLOCKS, LENSES

NONE = 999
POSSIBLE = len(LENSES) * len(CLOCKS)


def settings():
    plans = {k: v for k, v in PROFILES.items() if k not in VARIANTS}
    plans.update(
        {
            "instant": (Setting(gate="off", cap=0), None, False),
            "time": (Setting(gate="off", cap=FULL, options=True), None, False),
            "once": (Setting(gate="off", cap=FULL, once=True), None, False),
            "once_gain": (Setting(once=True), 20, True),
            "risk": (Setting(gate="risk"), 20, True),
            "all": (Setting(gate="all"), 20, True),
            "now_ok": (Setting(read_at=0, ask_at=0), 0, True),
            "later": (Setting(ask_at=0), 20, True),
            "watch": (Setting(ask_at=0, park=True), 20, True),
            "gain_photo": (Setting(camera=True), 20, True),
            "gain_time": (Setting(options=True), 20, True),
        }
    )
    for cap in CLOCKS[:-1]:
        for gate in ("off", "gain"):
            s = Setting(gate=gate, cap=cap)
            plans[f"{gate}_{cap}"] = (s, 20, True)
    for at in (EARLY, 0):
        for waiting in ("free", "park"):
            for lag in (0, 5, 6, 20, 21, 25, 26):
                plans[f"reply_{at}_{waiting}_{lag}"] = (
                    Setting(ask_at=at, park=waiting == "park"),
                    lag,
                    True,
                )
    return plans


def forecast(model, d, v):
    """A bank of predictions. A row at t is readable only if still holding then."""
    asks = {
        (at, g): request(model, at, d["signal"][:, k], g)
        for k, at in enumerate((EARLY, 0))
        for g in GATES
    }
    local = []
    picture = []
    valid = np.isfinite(v["extra"]).all(1)
    for k, t in enumerate(CLOCKS):
        x = d["signal"][:, k + 1]
        pred = score(model, t, x)
        local.append(pred)
        alt = pred.copy()
        if t >= CAMERA and valid.any():
            alt[valid] = score(model, t, x[valid], v["extra"][valid])
        picture.append(alt)
    return {"ask": asks, "local": local, "picture": picture, "valid": valid}


def rulebook(d, prediction, s, lag, permit, *, force=None):
    n = len(d["seed"])
    if lag is not None and (type(lag) is not int or lag < 0):
        raise ValueError("invalid delay")
    asked = prediction["ask"].get((s.read_at, s.gate), np.full(n, s.gate == "all"))
    at = np.where(asked, s.ask_at + lag, NONE) if lag is not None else np.full(n, NONE)
    on_time = at <= s.cap
    done = np.zeros(n, bool)
    action = np.full(n, -1, dtype=int)
    initial = np.full(n, -1, dtype=int)
    capture = np.zeros(n, bool)
    seen = np.zeros(n, bool)
    revisions = np.zeros(n, dtype=int)
    intent = np.full(n, -1, dtype=int)
    for k, t in enumerate(CLOCKS):
        active = ~done
        if not active.any():
            break
        # A loss of support terminates this history BEFORE the next decision.
        veto = active & (d["hold"][:, k, 0] <= 0.02)
        action[veto] = k * len(LENSES)
        done[veto] = True
        active = ~done
        authorized = on_time & (at <= t) & permit
        pending = asked & (at > t)
        cap = np.where(authorized, FULL, s.cap)
        if (active & (t > cap)).any():
            raise ValueError("late clock")
        if s.camera and t >= CAMERA:
            seen |= active & capture & prediction["valid"]
        if force is not None:
            if k == 0:
                intent[:] = force
        elif k == 0 or not s.once:
            for upper in set(cap[active].tolist()):
                mask = active & (cap == upper)
                values = prediction["picture" if s.camera else "local"][k][mask]
                selected = choose(values, t, upper, s.options)
                if k:
                    revisions[mask] += selected != intent[mask]
                intent[mask] = selected
        if k == 0:
            initial = intent.copy()
        intended = (intent // len(LENSES)) * STEP
        assert not (active & ((intended < t) | (intended > cap))).any()
        release = active & (intended == t) & ~(s.park & pending & (t < s.cap))
        action[release] = k * len(LENSES) + intent[release] % len(LENSES)
        done[release] = True
        if t == 0 and s.camera:
            capture = ~done
    if not done.all():
        raise ValueError("no release or veto")
    k, method = np.divmod(action, len(LENSES))
    i = np.arange(n)
    held = d["hold"][i, k]
    stop = held[:, 6].astype(int)
    veto = held[:, 0] <= 0.02
    accepted = on_time & (at <= stop - veto.astype(int))
    arrived = np.where(accepted, at, NONE)
    grant = accepted & permit
    assert not ((stop > s.cap) & ~grant).any()
    return {
        "action": action,
        "initial": initial,
        "revisions": revisions,
        "asked": asked,
        "due": at,
        "arrived": arrived,
        "permit": grant,
        "extra": stop > s.cap,
        "wait": stop,
        "veto": veto,
        "lens": method,
        "capture": capture,
        "seen": seen,
    }


def assess(d, r):
    """Independent outcomes, evaluated only after the choice has been recorded."""
    i = np.arange(len(d["seed"]))
    k, b = np.divmod(r["action"], len(LENSES))
    held = d["hold"][i, k]
    h = d["hand"][i, k, b]
    g = d["grid"][i, k, b]
    picks = d["picks"][i, k, b]
    issued = h[:, 0] == 1
    intact = (held[:, 3] == 1) & (d["history"] == 1)
    valid = issued & (h[:, 1] == 1) & intact
    ok = g[..., 0] == 1
    badlimit = g[..., 1] == 0
    assert np.array_equal(ok, valid[:, None] & (g[..., 1:5] == 1).all(-1))
    return r | {
        "program": picks[:, 0],
        "finger": picks[:, 1],
        "opened": held[:, 4] == 1,
        "retained": held[:, 3] == 1,
        "min_n": held[:, 1],
        "span_mm": held[:, 2],
        "unknown": ~issued,
        "invalid": issued & (h[:, 1] == 0),
        "bad": issued & ~valid,
        "limit": badlimit.any(-1),
        "limits": badlimit,
        "ok": ok,
        "three": ok.all(-1),
        "nominal": ok[:, 0],
        "travel": g[:, 0, -1],
        "prep": held[:, 5],
        "vy": h[:, 11],
        "score": g,
        "handoff": h,
    }


def play(model, d, v):
    pred = forecast(model, d, v)
    selections = {}
    for k, t in enumerate(CLOCKS):
        selections[f"fixed_{t}"] = rulebook(
            d, pred, Setting(gate="off", cap=t), None, False, force=k * len(LENSES)
        )
    # Post-hoc ablation on the same precomputed grid. No learned upstream
    # routing, but the downstream aim controller still uses its own feedback.
    selections["fixed_aim"] = rulebook(
        d, pred, Setting(gate="off", cap=0), None, False, force=LENSES.index("aim")
    )
    for name, (s, lag, permit) in settings().items():
        selections[name] = rulebook(d, pred, s, lag, permit)
    # These hold a chosen part of the plan fixed. They are diagnostic
    # decompositions, not independent recommendations to change the system.
    selections["at_gain_time"] = rulebook(
        d,
        pred,
        Setting(gate="off", cap=FULL),
        None,
        False,
        force=selections["gain"]["action"] // 2 * 2,
    )
    for a, b in (
        ("denied", "local"),
        ("silent", "local"),
        ("later", "local"),
        ("now", "local"),
        ("ready", "all"),
        ("gain", "gain_5"),
        ("local", "off_5"),
        ("local", "reply_0_free_6"),
        ("last", "reply_-20_park_25"),
        ("expired", "reply_-20_park_26"),
    ):
        np.testing.assert_array_equal(selections[a]["action"], selections[b]["action"])
    return {name: assess(d, r) for name, r in selections.items()}


def alternatives(folder, d, v):
    result = play(edition(folder, "gain")[0], d, v)
    for variant in VARIANTS:
        m = edition(folder, variant)[0]
        for name, row in play(m, d, v).items():
            if name.startswith("fixed_"):
                continue
            if variant != "excluded" and name.startswith(
                ("reply_", "off_", "gain_0", "gain_5", "gain_10", "gain_15")
            ):
                continue
            result[variant if name == "gain" else f"{variant}_{name}"] = row
    return result
