"""Frozen vision and property readouts for variable-length handover histories.

This module receives no contact or scoring arrays. Decisions are per turn.
Global conversion to the pen's indexed frame is only done after predictions.
"""

from dataclasses import dataclass

import numpy as np
from calibrated import gain
from confidence import approve, current, signed_offset
from desk_signals import CLOCK, Packet, recorded
from monitor import Monitor, load
from observer import LEADS, STEPS, TIME, accepted, permission, replay, retained
from property_filter import ACTIVE, STAGE, PropertyMemory, combine, load_weights
from turn_sense import LAG, decision, decode, feature, recurrence, summarize


@dataclass
class Readout:
    y: dict
    lead_ok: np.ndarray
    sign: np.ndarray
    used: np.ndarray
    values: np.ndarray
    report: np.ndarray
    old: np.ndarray
    stop: dict


def variable_history(packets, y, actor):
    """Group averages by actual uninterrupted grip, never by file number."""
    weights = load_weights()
    useful = current(y) & ACTIVE
    props = y["properties"][..., [1, 0, 2]]
    values = np.empty_like(props, dtype=float)
    sign = np.zeros(useful.shape, np.int8)
    prev = None
    for i, packet in enumerate(packets):
        s = packet.spin
        if s.first:
            initial = actor[i, 0, :3].copy()
            total = np.zeros(3)
            count = 0
        elif (
            prev is None
            or prev.serial != packet.serial
            or s.segment != prev.spin.segment
            or s.turn != prev.spin.turn + 1
            or s.start != prev.spin.end
            or packet.order != prev.order
        ):
            raise ValueError("Noncontiguous handover")
        valid = useful[i, :, None]
        sums = total + np.where(valid, props[i], 0).cumsum(0, dtype=float)
        counts = count + valid.cumsum(0)
        average = sums / np.maximum(1, counts)
        sources = np.stack(
            (np.broadcast_to(initial, average.shape), actor[i, :, :3], average), -1
        )
        value, direction = combine(sources, weights[STAGE[s.turn]])
        values[i] = np.where(valid, value, np.nan)
        sign[i] = np.where(useful[i], direction, 0)
        total = sums[-1]
        count = counts[-1, 0]
        prev = packet
    values[..., 1] = np.where(sign != 0, values[..., 1], np.nan)
    return useful, values, sign


def legacy(prior, q, u, px, repeat, actor):
    # Vector form of turn_sense.Horizon.predict, including the first q fallback.
    previous = np.concatenate((q[:, :1], q[:, :-1]), axis=1)
    views = np.full((len(q), STEPS, 4), np.nan, dtype=px.dtype)
    views[:, ::2] = accepted(px)
    x = feature(prior, TIME, q, previous, u, views, actor, repeat[:, None])
    h = np.zeros((len(q), prior["wh"].shape[0]), dtype=np.float32)
    out = []
    for sample in x.transpose(1, 0, 2):
        h, one = recurrence(prior, h, sample)
        out.append(one)
    y = decode(prior, TIME, np.stack(out, axis=1))
    return y, decision(prior, summarize(y, np.isfinite(views).all(-1)))


def predict(packets: list[Packet], assets, blind=False):
    """Use the same packet sequence for natural and all-missing replays."""
    model, params, prior, coef = assets
    q = np.stack([p.enc[:, 13:] for p in packets])
    u = np.stack([p.prior[:, 13:] for p in packets])
    px = np.stack([p.images for p in packets])
    if blind:
        px[:] = np.nan
    repeat = np.asarray([p.repeat for p in packets])
    actor = np.stack([p.actor for p in packets])
    y = replay(model, q, u, px, repeat)
    y["width"] *= gain(params, CLOCK, y["age"])
    old, original = legacy(prior, q, u, px, repeat, actor)
    stop = {
        "old_angles": original & retained(q, u),
        "rgb": permission(model, y, q, u)["approved"],
        "fusion": approve(coef, model, y, old, q, u),
    }
    used, values, sign = variable_history(packets, y, actor)
    lead_ok = np.stack([current(y, h) & (CLOCK + h <= 3360) for h in LEADS], -1)
    r = Readout(y, lead_ok, signed_offset(y), used, values, sign, old, stop)
    if blind:
        assert not (
            r.lead_ok.any()
            or r.sign.any()
            or r.used.any()
            or r.report.any()
            or np.isfinite(r.values).any()
        )
        assert not any(v.any() for v in r.stop.values())
    return r


class Streaming:
    """Assert that batching reproduces the public causal interfaces on RGB."""

    def __init__(self, assets):
        self.assets = assets
        self.checked = {}

    def __call__(self, packet, rgb):
        if not packet.repeat:
            self.memory = PropertyMemory()
        reader = Monitor(self.assets, repeat=packet.repeat, order=packet.order)
        actor = packet.actor
        val = np.full((STEPS, 3), np.nan)
        signs = np.zeros(STEPS, np.int8)
        leads = np.zeros((STEPS, len(LEADS)), bool)
        for i, t in enumerate(CLOCK):
            args = {} if i % 2 else {"rgb": rgb[i // 2], "exposure": int(t - LAG)}
            result = reader.update(int(t), packet.enc[i], packet.prior[i], **args)
            reader.after_action(t, actor[i])
            prop = self.memory.update(reader, t, actor[i])
            signs[i] = result["offset_sign"] or 0
            leads[i] = [h in result["forecasts"] for h in LEADS]
            if prop is not None:
                val[i] = [prop[k] for k in ("mass_g", "offset_mm", "friction")]
        trajectory = np.stack([item["pose"] for item in reader.sensor.values])
        self.checked[(packet.serial, packet.spin.index)] = (
            trajectory,
            leads,
            val,
            signs,
            reader.finish(),
        )

    def verify(self, packets, result):
        errors = []
        for i, p in enumerate(packets):
            key = (p.serial, p.spin.index)
            if key not in self.checked:
                continue
            pose, leads, val, signs, calls = self.checked[key]
            np.testing.assert_allclose(pose, result.y["pose"][i], atol=3e-4, rtol=2e-5)
            np.testing.assert_array_equal(leads, result.lead_ok[i])
            np.testing.assert_array_equal(signs, result.sign[i])
            np.testing.assert_allclose(val, result.values[i], atol=3e-4, rtol=2e-5)
            assert {name: bool(result.stop[name][i]) for name in calls} == calls
            errors.append(float(abs(pose - result.y["pose"][i]).max()))
        assert len(errors) == len(self.checked)
        return max(errors, default=None)


def collect(folder, rows):
    assets = load(dual=True)
    check = Streaming(assets)
    spins = []
    packets = []
    checks = []
    for row in rows:
        series, data, audit = recorded(folder, row, check)
        spins.append(series)
        packets.extend(data)
        checks.extend(audit)
    assert len(checks) == len(check.checked)
    proof = {
        "raw_spins": len(checks),
        "raw_spin_frames": sum(c["frames"] for c in checks),
        "raw_command_ticks": sum(c["commands"] for c in checks),
        "max_command_error_rad": max(
            (c["max_command_error"] for c in checks), default=None
        ),
        "max_actor_error": max((c["max_estimate_error"] for c in checks), default=None),
    }
    assert len(packets) == len(checks) or (folder / "samples").is_dir()
    if not packets:
        return spins, [], None, proof
    normal = predict(packets, assets)
    proof["max_streaming_pose_error"] = check.verify(packets, normal)
    blind = predict(packets, assets, True)
    proof.update(
        blind_tested=len(packets),
        blind_issued=int(blind.lead_ok.sum()),
        blind_signs=int(np.count_nonzero(blind.report)),
        blind_properties=int(blind.used.sum()),
        blind_stop={name: int(v.sum()) for name, v in blind.stop.items()},
    )
    return spins, packets, normal, proof
